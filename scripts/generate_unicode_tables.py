#!/usr/bin/env python3
"""Writes pkg/serve/unicode_tables.blood: the character classes the tokenizer regexes ask for, and NFC.

Needs the `regex` package, whose Unicode tables it reads: python3 scripts/generate_unicode_tables.py
"""
import pathlib
import unicodedata

import regex

OTHER, UPPER, LOWER, CASELESS, MARK, NUMBER, PUNCT_SYMBOL, PAIRS_UPPER_EVEN, PAIRS_UPPER_ODD = range(9)
CLASSES = (
    (UPPER, r"[\p{Lu}\p{Lt}]"),
    (LOWER, r"\p{Ll}"),
    (CASELESS, r"[\p{Lm}\p{Lo}]"),
    (MARK, r"\p{M}"),
    (NUMBER, r"\p{N}"),
    (PUNCT_SYMBOL, r"[\p{P}\p{S}]"),
)
END = 0x110000
OUT = pathlib.Path(__file__).resolve().parents[1] / "pkg/serve/unicode_tables.blood"


def classify():
    table = [OTHER] * END
    for number, pattern in CLASSES:
        matcher = regex.compile(pattern)
        for scalar in range(END):
            if not 0xD800 <= scalar < 0xE000 and matcher.match(chr(scalar)):
                table[scalar] = number
    return table


def ranges(table):
    """(start, class); upper and lower letters that take turns become one range."""
    out = []
    start = 0
    while start < END:
        end = start
        first = table[start]
        if first in (UPPER, LOWER):
            while end < END and table[end] == (first if (end - start) % 2 == 0 else UPPER + LOWER - first):
                end += 1
        if end - start >= 4:
            out.append((start, PAIRS_UPPER_EVEN if (first == UPPER) == (start % 2 == 0) else PAIRS_UPPER_ODD))
        else:
            end = start + 1
            while end < END and table[end] == first:
                end += 1
            out.append((start, first))
        start = end
    return out


def array(name, doc, kind, words, per_line):
    lines = [f"/// {line}" for line in doc] + [f"priv const {name}: [{kind}; {len(words)}] = ["]
    for at in range(0, len(words), per_line):
        lines.append("    " + ", ".join(words[at:at + per_line]) + ",")
    return lines + ["]", ""]


def nfc_tables():
    """Canonical decompositions, the pairs that join again, and the order of the marks."""
    apart, together, order = [], [], []
    last = 0
    for scalar in range(END):
        char = chr(scalar)
        rank = unicodedata.combining(char)
        if rank != last:
            order.append(f"0x{(scalar << 8) | rank:08X}u32")
            last = rank
        parts = unicodedata.decomposition(char).split()
        if not parts or parts[0].startswith("<") or 0xAC00 <= scalar <= 0xD7A3:
            continue
        first = int(parts[0], 16)
        second = int(parts[1], 16) if len(parts) > 1 else 0
        apart.append((scalar << 42) | (first << 21) | second)
        if second and unicodedata.normalize("NFC", char) == char:
            together.append((first << 42) | (second << 21) | scalar)
    pack = lambda values: [f"0x{value:016X}u64" for value in sorted(values)]
    return (
        array("NFC_APART", ["Canonical decompositions, `scalar << 42 | first << 21 | second`, second 0 if there is none."],
              "u64", pack(apart), 5)
        + array("NFC_TOGETHER", ["Pairs NFC joins, `first << 42 | second << 21 | joined`."], "u64", pack(together), 5)
        + array("NFC_MARK_ORDER", ["Combining classes, `first scalar << 8 | class`, up to the next entry."], "u32", order, 8)
    )


def main():
    table = ranges(classify())
    words = [f"0x{(start << 4) | kind:07X}u32" for start, kind in table]
    lines = [
        "namespace bloodengine.serve",
        "",
        "/// Written by scripts/generate_unicode_tables.py, don't edit by hand.",
        "/// Each entry is `first scalar << 4 | class` and holds up to the next entry. Classes: 0 none of these,",
        "/// 1 `\\p{Lu}\\p{Lt}`, 2 `\\p{Ll}`, 3 `\\p{Lm}\\p{Lo}`, 4 `\\p{M}`, 5 `\\p{N}`, 6 `\\p{P}\\p{S}`,",
        "/// 7 upper and lower letters in turn with upper on even scalars, 8 the same with upper on odd ones.",
        f"priv const UNICODE_CLASS_RANGES: [u32; {len(words)}] = [",
    ]
    for at in range(0, len(words), 8):
        lines.append("    " + ", ".join(words[at:at + 8]) + ",")
    lines += ["]", "", *nfc_tables(), BODY]
    OUT.write_text("\n".join(lines), encoding="utf-8")


BODY = '''\
priv fn unicode_class_non_ascii(cp: u32) -> u32 {
    let lo: u64 = 0u64
    let hi: u64 = UNICODE_CLASS_RANGES.len()
    while hi - lo > 1u64 {
        let mid = (lo + hi) / 2u64
        if (UNICODE_CLASS_RANGES[mid] >> 4u32) <= cp {
            lo = mid
        } else {
            hi = mid
        }
    }
    let kind = UNICODE_CLASS_RANGES[lo] & 15u32
    if kind < 7u32 {
        return kind
    }
    if (kind == 7u32) == ((cp & 1u32) == 0u32) { 1u32 } else { 2u32 }
}

/// Class of a scalar, 0 to 6 as above.
@inline
pub fn unicode_class(cp: u32) -> u32 {
    if cp <= 0x7Fu32 {
        if cp >= 0x61u32 && cp <= 0x7Au32 { return 2u32 }
        if cp >= 0x41u32 && cp <= 0x5Au32 { return 1u32 }
        if cp <= 0x20u32 || cp == 0x7Fu32 { return 0u32 }
        if cp >= 0x30u32 && cp <= 0x39u32 { return 5u32 }
        return 6u32
    }
    unicode_class_non_ascii(cp)
}

/// The entry with these upper bits, which are the scalar or the pair, `.None` if the table has none.
priv fn nfc_find(table: [u64], upper: u64, shift: u32) -> Option<u64> {
    let lo: u64 = 0u64
    let hi: u64 = table.len()
    while lo < hi {
        let mid = (lo + hi) / 2u64
        if (table[mid] >> shift) < upper {
            lo = mid + 1u64
        } else {
            hi = mid
        }
    }
    if lo < table.len() && (table[lo] >> shift) == upper {
        return .Some(table[lo])
    }
    .None
}

priv fn nfc_mark_order(cp: u32) -> u32 {
    if cp < 0x0300u32 {
        return 0u32
    }
    let lo: u64 = 0u64
    let hi: u64 = NFC_MARK_ORDER.len()
    while hi - lo > 1u64 {
        let mid = (lo + hi) / 2u64
        if (NFC_MARK_ORDER[mid] >> 8u32) <= cp {
            lo = mid
        } else {
            hi = mid
        }
    }
    NFC_MARK_ORDER[lo] & 255u32
}

/// Takes a scalar apart as far as it goes; Hangul syllables and most of CJK stay whole, they never change.
priv fn nfc_push_apart(cp: u32, mut out: Vec<u32>) {
    let rest: Vec<u32> = []
    let cur = cp
    while cur >= 0x00C0u32 && !(cur >= 0x3400u32 && cur < 0xF900u32) {
        let .Some(entry) = nfc_find(NFC_APART, cur.to_u64(), 42u32) else { break }
        let second = (entry & 0x1FFFFFu64).to_u32()
        if second != 0u32 {
            rest.push(second)
        }
        cur = ((entry >> 21u32) & 0x1FFFFFu64).to_u32()
    }
    out.push(cur)
    let left = rest.len()
    while left > 0u64 {
        left -= 1u64
        out.push(rest[left])
    }
}

/// What two scalars join to, 0 if they stay two.
priv fn nfc_join(first: u32, second: u32) -> u32 {
    if first >= 0x1100u32 && first <= 0x1112u32 && second >= 0x1161u32 && second <= 0x1175u32 {
        return 0xAC00u32 + ((first - 0x1100u32) * 21u32 + (second - 0x1161u32)) * 28u32
    }
    if first >= 0xAC00u32 && first <= 0xD7A3u32 && (first - 0xAC00u32) % 28u32 == 0u32
        && second >= 0x11A8u32 && second <= 0x11C2u32
    {
        return first + (second - 0x11A7u32)
    }
    match nfc_find(NFC_TOGETHER, (first.to_u64() << 21u32) | second.to_u64(), 21u32) {
        .Some(entry) => (entry & 0x1FFFFFu64).to_u32(),
        .None => 0u32,
    }
}

/// Unicode NFC of a run of scalars.
pub fn nfc_scalars(text: [u32]) -> Vec<u32> {
    let apart: Vec<u32> = Vec.with_capacity(text.len())
    for cp in text {
        nfc_push_apart(cp, mut apart)
    }
    // marks on one letter in their order, equal ones as they came
    let marks: Vec<u32> = []
    let place: Vec<u64> = []
    let i: u64 = 0u64
    while i < apart.len() {
        let rank = nfc_mark_order(apart[i])
        if rank == 0u32 {
            i += 1u64
            continue
        }
        // One run of marks. Most are in order already, and that costs no memory.
        let last = rank
        let in_order = true
        let end = i + 1u64
        while end < apart.len() {
            let next = nfc_mark_order(apart[end])
            if next == 0u32 { break }
            in_order = in_order && last <= next
            last = next
            end += 1u64
        }
        if !in_order && end - i <= 32u64 {
            for k in (i + 1u64)..end {
                let at = k
                while at > i && nfc_mark_order(apart[at - 1u64]) > nfc_mark_order(apart[at]) {
                    let held = apart[at - 1u64]
                    apart[at - 1u64] = apart[at]
                    apart[at] = held
                    at -= 1u64
                }
            }
        } else if !in_order {
            // A long run is counted into its classes: moving each mark by swaps takes minutes on 100,000 of them.
            marks.clear()
            place.clear()
            for _ in 0u64..257u64 { place.push(0u64) }
            for k in i..end {
                marks.push(apart[k])
                place[nfc_mark_order(apart[k]).to_u64() + 1u64] += 1u64
            }
            for r in 1u64..257u64 { place[r] += place[r - 1u64] }
            for mark in marks {
                let class = nfc_mark_order(mark).to_u64()
                apart[i + place[class]] = mark
                place[class] += 1u64
            }
        }
        i = end
    }
    let out: Vec<u32> = Vec.with_capacity(apart.len())
    let base: Option<u64> = .None
    let last_rank: u32 = 0u32
    for cp in apart {
        let rank = nfc_mark_order(cp)
        if base is .Some(b) {
            // only what nothing of the same or a higher class stands before can reach the letter
            if (out.len() == b + 1u64) || (last_rank != 0u32 && last_rank < rank) {
                let joined = nfc_join(out[b], cp)
                if joined != 0u32 {
                    out[b] = joined
                    continue
                }
            }
        }
        if rank == 0u32 {
            base = .Some(out.len())
        }
        last_rank = rank
        out.push(cp)
    }
    out
}
'''

if __name__ == "__main__":
    main()
