# TickRT

A tick-driven GPU + AI runtime simulator with a Ripes-style GUI (C++20, CMake, Dear ImGui, GoogleTest).

## Build and test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Language

- Talk to the user in Chinese unless they ask otherwise.
- Specs may be written in Chinese.
- Everything else is English: code, comments, identifiers, README, commit messages, PR titles and bodies, plans, simulator UI text, CLI output, error messages, test names.

## What gets committed

- Always commit `CLAUDE.md`.
- Never commit specs or plans. They live untracked (gitignored) in the main checkout:
  - `/Users/BoyingChen/Projects/tickrt/docs/superpowers/specs/`
  - `/Users/BoyingChen/Projects/tickrt/docs/superpowers/plans/`

  Worktrees do not contain them, so always refer to them by these absolute paths.
- Commit messages and PR titles follow Conventional Commits: `type(scope): summary`, e.g. `feat(gui): add timeline panel`, `fix(runtime): reject host-to-host copies`.
- PR bodies use three sections: `## Summary`, `## Changes`, `## Testing`.

## Workflow for every change

1. **Worktree first.** Before modifying anything, create a fresh git worktree from an up-to-date `main`: branch `<type>/<short-name>`, path `.worktrees/<short-name>` (gitignored).
2. **Clarify.** Use `superpowers:brainstorming` to discuss requirements. Once they are fully clarified, write the spec.
3. **Choose a track.**
   - Simple requirement: implement directly, add or update tests, run the full test suite, verify the result, then go to step 7.
   - Complex requirement: continue with step 4.
4. **Plan.** Write a detailed plan with `superpowers:writing-plans`.
5. **Codex plan review.**
   - Use the official Codex plugin: the Agent tool with `subagent_type: "codex:codex-rescue"`, read-only (no `--write`), `--model gpt-6.1-sol --effort xhigh`. Give it the absolute spec and plan paths and ask for issues ranked P0 / P1 / P2, each with the plan section it refers to.
   - Fix every P0 and P1; fix P2 when it is worth it. Re-review. At most three review rounds; stop early once no P0 or P1 remains.
   - Then hand the final plan to the user, together with a digest of the Codex feedback in no more than five sentences. Wait for approval before executing.
6. **Execute and Codex diff review.**
   - Execute the plan and run all tests.
   - Run Codex again with the same tool and settings, read-only, asking whether the branch diff against `main` matches the plan and spec, with findings ranked P0 / P1 / P2.
   - Fix confirmed problems and re-run the review, at most three rounds; if problems remain, stop and ask the user.
   - When the diff matches, give the user concrete verification steps and wait for their confirmation.
7. **Finish.** Push the branch, open a PR with `gh`, squash-merge it, delete the remote and local branch, and remove the worktree.
