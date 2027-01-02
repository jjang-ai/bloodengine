/*
 * Copy drafts: guess the next tokens by following text that is already in the chat.
 *
 * Rewriting a file repeats long stretches of the prompt. The neural drafter guesses a few tokens at
 * a time. This reads them straight from the prompt and uses no GPU time. Every token is still checked
 * by the model, so a wrong copy is thrown away and only costs time.
 *
 * Host only, no CUDA. Choices depend on token history and earlier results alone, never on timings,
 * so every rank of a split model picks the same draft.
 */
#pragma once

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace bloodengine::spark {

/*
 * Keeps score of text found by a short match (4 words): is checking it worth more than the drafter's own pass?
 * Costs are in rows of a check; a check also costs about 3.5 rows at any width and a draft about 1.7 (one Spark).
 * Like the copies, it depends on tokens alone, so every rank decides the same.
 */
class CopyTrust {
public:
    void reset() { *this = CopyTrust(); }

    /* `len` found words on their own, instead of a drafted pass. */
    bool alone(uint32_t len) {
        const float l = static_cast<float>(len);
        return allow(alone_, kAlone, (1.0f + alone_ * l) * draft_cost() >= words_ * (kCheck + 1.0f + l));
    }
    /* Found words behind a draft: each adds a row. */
    bool tail() { return allow(tail_, kTail, tail_ * draft_cost() >= words_); }

    void saw_alone(uint32_t sent, uint32_t kept) { mix(alone_, share(sent, kept), 0.25f); }
    void saw_tail(uint32_t sent, uint32_t kept)  { mix(tail_, share(sent, kept), 0.25f); }
    void saw_draft(uint32_t sent, uint32_t kept) {
        mix(words_, 1.0f + static_cast<float>(kept), 0.1f);
        mix(rows_, 1.0f + static_cast<float>(sent), 0.1f);
    }

private:
    static constexpr float kAlone = 0.3f, kTail = 0.5f; /* share kept, before anything is known */
    static constexpr float kCheck = 3.5f, kDraft = 1.7f;

    static float share(uint32_t sent, uint32_t kept) {
        return static_cast<float>(std::min(sent, kept)) / static_cast<float>(std::max(1u, sent));
    }
    static void mix(float& a, float v, float w) { a += w * (v - a); }
    /* A refusal raises the share, slower above its start, so that it is tried again now and then wherever the limit is. */
    static bool allow(float& q, float start, bool ok) {
        if (!ok) q = std::min(1.0f, q + (q < start ? 0.01f : 0.002f));
        return ok;
    }
    float draft_cost() const { return kCheck + kDraft + rows_; }

    float alone_ = kAlone, tail_ = kTail;
    float words_ = 3.0f, rows_ = 5.0f; /* of a drafted pass */
};

class CopyDraft {
public:
    static constexpr uint32_t kKey      = 8u;  /* tokens in an index key */
    static constexpr uint32_t kMinNew   = 12u; /* match length before copying from a new place */
    static constexpr uint32_t kMinMax   = 32u;
    static constexpr uint32_t kResume   = 3u;  /* match length to go on near the last place */
    static constexpr uint32_t kGap      = 8u;  /* tokens an edit may add or drop before going on */
    static constexpr uint32_t kResumeIn = 48u; /* give up on the last place after this many tokens */

    CopyTrust trust; /* for this chat */

    void reset() {
        trust.reset();
        last_.clear();
        tail_.clear();
        indexed_ = 0u;
        src_ = at_ = 0u;
        following_ = false;
        min_new_ = kMinNew;
        rows_ = kStartRows;
        sent_ = misses_ = 0u;
    }

    void set_media_tokens(int32_t image_token_id, int32_t video_token_id = -1) noexcept {
        image_token_id_ = image_token_id;
        video_token_id_ = video_token_id;
    }

    bool is_media_tok(int32_t t) const noexcept {
        return (image_token_id_ >= 0 && t == image_token_id_) ||
               (video_token_id_ >= 0 && t == video_token_id_);
    }

    /* `hist` is the whole chat including the newest token. Fills `out` with up to
     * `min(max_rows - 1, room)` tokens; returns false when there is nothing worth copying. */
    bool propose(const std::vector<int32_t>& hist, uint32_t max_rows, uint32_t room, std::vector<int32_t>& out) {
        out.clear();
        sent_ = 0u;
        const size_t n = hist.size();
        if (max_rows < 2u || room == 0u || n <= kKey) return false;
        if (is_media_tok(hist[n - 1u])) return false;
        if (!same_chat(hist)) reset(); /* another chat, or this one was cut back */
        index(hist);

        size_t from = 0u;
        if (!resume(hist, from) && !find(hist, from)) return false;

        const uint32_t rows = std::min(max_rows, rows_);
        size_t take = std::min<size_t>({ rows - 1u, room, n - from });
        for (size_t i = 0u; i < take; ++i) {
            if (is_media_tok(hist[from + i])) {
                take = i;
                break;
            }
        }
        if (take == 0u) return false;
        out.assign(hist.begin() + static_cast<std::ptrdiff_t>(from),
                   hist.begin() + static_cast<std::ptrdiff_t>(from + take));
        src_  = from;
        at_   = n;
        following_ = true;
        sent_ = static_cast<uint32_t>(take);
        return true;
    }

    /* Report how many tokens of the last copy the model agreed with. */
    void observe(uint32_t accepted) {
        if (sent_ == 0u) return;
        trust.saw_alone(sent_, accepted); /* an edit that copies well lets short matches in too */
        if (accepted >= sent_) {
            rows_ = std::min(rows_ * 2u, 1024u);
            min_new_ = kMinNew;
            misses_ = 0u;
        } else {
            rows_ = kStartRows;
            misses_ = (accepted == 0u) ? misses_ + 1u : 0u;
            if (misses_ >= 2u) following_ = false; /* the text has moved on from this place */
            if (accepted >= 4u) min_new_ = kMinNew;
            else min_new_ = std::min(min_new_ + 4u, kMinMax);
        }
        sent_ = 0u;
    }

    /* A shared check had room for fewer tokens than `propose` gave: only the first `n` were sent. */
    void sent_only(uint32_t n) { sent_ = std::min(sent_, n); }

private:
    static constexpr uint32_t kStartRows = 8u;
    static constexpr uint32_t kTail = 64u;

    static uint64_t key(const int32_t* t) {
        uint64_t h = 0x9E3779B97F4A7C15ULL;
        for (uint32_t i = 0u; i < kKey; ++i) {
            h ^= static_cast<uint32_t>(t[i]);
            h *= 0xBF58476D1CE4E5B9ULL;
            h ^= h >> 29;
        }
        return h;
    }

    /* Index every key that ends before the newest token, so a lookup never finds itself. */
    void index(const std::vector<int32_t>& hist) {
        const size_t end = hist.size() - 1u;
        for (size_t e = std::max<size_t>(indexed_, kKey); e <= end; ++e) {
            bool has_media = false;
            if (image_token_id_ >= 0 || video_token_id_ >= 0) {
                for (uint32_t j = 0u; j < kKey; ++j) {
                    if (is_media_tok(hist[e - kKey + j])) { has_media = true; break; }
                }
            }
            if (!has_media) last_[key(hist.data() + e - kKey)] = e;
        }
        indexed_ = end + 1u;
        const size_t keep = std::min<size_t>(kTail, indexed_);
        tail_.assign(hist.begin() + static_cast<std::ptrdiff_t>(indexed_ - keep),
                     hist.begin() + static_cast<std::ptrdiff_t>(indexed_));
    }

    /* The indexed part still ends the way it did. If an older part changed, the worst case is a missed
     * copy: `match` always compares the tokens that are there now. */
    bool same_chat(const std::vector<int32_t>& hist) const {
        return indexed_ <= hist.size() &&
               std::equal(tail_.begin(), tail_.end(),
                          hist.begin() + static_cast<std::ptrdiff_t>(indexed_ - tail_.size()));
    }

    /* Count equal tokens going back from `from` and from the end of the chat. */
    static uint32_t match(const std::vector<int32_t>& hist, size_t from, uint32_t limit) {
        const size_t n = hist.size();
        uint32_t m = 0u;
        while (m < limit && m < from && hist[from - 1u - m] == hist[n - 1u - m]) ++m;
        return m;
    }

    /* Go on from the last place: straight on, or a few tokens away when the edit changed the length. */
    bool resume(const std::vector<int32_t>& hist, size_t& from) {
        const size_t n = hist.size();
        if (!following_) return false;
        if (n < at_ || n - at_ > kResumeIn) { following_ = false; return false; }
        const size_t straight = src_ + (n - at_);
        for (uint32_t d = 0u; d <= kGap; ++d) {
            for (int side = 0; side < (d == 0u ? 1 : 2); ++side) {
                if (side == 1 && straight < d) continue;
                const size_t p = (side == 0) ? straight + d : straight - d;
                if (p == 0u || p >= n) continue;
                if (match(hist, p, kResume) >= kResume) { from = p; return true; }
            }
        }
        return false;
    }

    bool find(const std::vector<int32_t>& hist, size_t& from) const {
        if (image_token_id_ >= 0 || video_token_id_ >= 0) {
            for (uint32_t j = 0u; j < kKey; ++j) {
                if (is_media_tok(hist[hist.size() - kKey + j])) return false;
            }
        }
        const auto it = last_.find(key(hist.data() + hist.size() - kKey));
        if (it == last_.end() || it->second >= hist.size()) return false;
        from = it->second;
        return match(hist, from, min_new_) >= min_new_;
    }

    std::unordered_map<uint64_t, size_t> last_; /* key -> position of the token after it */
    std::vector<int32_t> tail_; /* the last indexed tokens, to notice another chat */
    size_t   indexed_ = 0u; /* next key end to index */
    size_t   src_ = 0u;     /* place the last copy started from ... */
    size_t   at_  = 0u;     /* ... when the chat was this long */
    bool     following_ = false;
    uint32_t min_new_ = kMinNew;
    uint32_t rows_ = kStartRows;
    uint32_t sent_ = 0u;
    uint32_t misses_ = 0u;
    int32_t  image_token_id_ = -1;
    int32_t  video_token_id_ = -1;
};

/* One chat's text and copy draft, for checks shared by several chats. */
class SeatCopy {
public:
    void set_media_tokens(int32_t image_token_id, int32_t video_token_id = -1) noexcept {
        image_token_id_ = image_token_id;
        video_token_id_ = video_token_id;
        draft_.set_media_tokens(image_token_id, video_token_id);
    }

    /* `n` tokens were run at `pos`. What was there before, such as guesses that failed, is replaced. */
    void note(uint32_t pos, const int32_t* toks, uint32_t n) {
        if (pos > chat_.size()) { chat_.clear(); return; } /* part of the text is missing: don't copy */
        chat_.resize(pos);
        chat_.reserve(pos + n);
        for (uint32_t i = 0u; i < n; ++i) {
            const int32_t t = toks[i];
            if ((image_token_id_ >= 0 && t == image_token_id_) ||
                (video_token_id_ >= 0 && t == video_token_id_)) {
                /* Replace placeholder tokens with position-unique negative sentinels so spans never match! */
                chat_.push_back(-static_cast<int32_t>(pos + i + 1u));
            } else {
                chat_.push_back(t);
            }
        }
    }

    bool propose(int32_t newest, uint32_t pos, uint32_t max_rows, uint32_t room, std::vector<int32_t>& out) {
        out.clear();
        if (pos == 0u || pos > chat_.size()) return false;
        if ((image_token_id_ >= 0 && newest == image_token_id_) ||
            (video_token_id_ >= 0 && newest == video_token_id_)) return false;
        note(pos, &newest, 1u);
        if (!draft_.propose(chat_, max_rows, room, out)) return false;
        for (size_t i = 0u; i < out.size(); ++i) {
            if (out[i] < 0) {
                out.resize(i);
                break;
            }
        }
        return !out.empty();
    }

    void observe(uint32_t sent, uint32_t accepted) {
        draft_.sent_only(sent);
        draft_.observe(accepted);
        if (sent == 0u) return;
        const float tried = static_cast<float>(accepted < sent ? accepted + 1u : sent);
        hit_ += 0.25f * (static_cast<float>(std::min(accepted, sent)) / tried - hit_);
    }

    /* Chance that a copied token is right; never so low that the chat stops trying. */
    float hit() const { return std::max(hit_, 0.5f); }

private:
    std::vector<int32_t> chat_;
    CopyDraft draft_;
    float hit_ = 0.95f;
    int32_t image_token_id_ = -1;
    int32_t video_token_id_ = -1;
};

} // namespace bloodengine::spark
