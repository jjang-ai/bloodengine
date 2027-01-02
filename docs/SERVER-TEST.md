# Server test

`scripts/server_test.py` starts `bloodengine serve` with a small real model, checks that it works, and stops it again. It takes a few seconds on an M2 Pro.

Build the program and the engine library for your machine first ([steps](ROADMAP.md#find-your-machine)). Then:

```sh
python3 scripts/server_test.py --model /path/to/Qwen3-1.7B-Q8_0.gguf
```

| Step | Passes when |
|---|---|
| start | The server answers and the model is loaded |
| chat | 9 + 14 is 23, and the answer ends by itself |
| stream | The answer comes in several pieces that add up to the same text as without streaming, and `[DONE]` comes last |
| tool call | The model calls the tool it was given, with the right city |
| JSON schema | The answer is JSON that fits the schema |
| cancel | The server notices a closed chat within 3 seconds, long before the answer would have ended, and answers the next one |
| restart | A new server on the same port gives the same answer |
| stop | The server is still running, and ends within 15 seconds without a crash |

The exit code is 0 when every step passes, 1 when one fails and 2 for wrong arguments. After a failure it prints the last lines of the server log and where the whole log is.

## Options

| Option | Meaning |
|---|---|
| `--model <path>` | `.gguf` file or model folder (required) |
| `--engine <path>` | The `bloodengine` program. Default: the one in the repository folder, then `PATH` |
| `--serve-args="..."` | More arguments for `serve`, for example `--serve-args="--spec off"`. Keep the `=` |
| `--timeout <seconds>` | How long to wait for a start or an answer. Default: 120 |

## Notes

- Use a model that can add, call tools and follow instructions. A much smaller one can fail a step although the server is fine. Tried with [`Qwen3-1.7B-Q8_0.gguf`](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF) (1.8 GB).
- Thinking is switched off except for the tool call. A model that thinks anyway can run out of its 400 tokens and fail a step.
- The server uses a free port, only on this machine, with `--max-batch 1 --max-context 4096`. Other servers are left alone.
- On Windows the stream step can fail when the prompt cache is empty: the first answer and the repeated one differ in a word. `--serve-args="--prefix-cache off"` shows whether that's the reason. See [Windows](ROADMAP.md#rtx-50-in-windows-itself).
- Python 3.9 or newer, standard library only.
