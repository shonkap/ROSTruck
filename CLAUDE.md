# Instructions for Claude

- `QUICK_GUIDE.md` is what the owner actually uses. When a change affects anything in it
  (commands, switch positions, voltages, safety behaviour), update it **in the same change**.
  Keep it short: details go in `README.md`. Check it with `python3 scripts/check_quick_guide.py`.
- Keep code easy to follow: descriptive function names, long functions split into short named
  steps, related code in one file, jargon explained in plain words.
- Several Claude sessions may be working in this folder at once. Run `git status` first, don't
  undo or overwrite changes you didn't make, and don't commit other people's files.
- Code in `ros2_ws` must run on Python 3.6 (the Jetson).
- Never write passwords or API keys into the repo.
