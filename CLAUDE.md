# TickRT

A tick-driven GPU + AI runtime simulator with a Ripes-style GUI (C++20, CMake, Dear ImGui, GoogleTest).

## Build and test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Debug builds run UBSan with `-fno-sanitize-recover`. Loading an out-of-range value of a C enum, e.g. `static_cast<simError_t>(99)`, aborts the test, so never test invalid enum values from C++.

## Comments

The user learns the architecture from the headers, so every header opens with an intuition block, placed after the `#include`s and right before `namespace tickrt {`:

1. A box diagram of the whole system: every layer from the host program down to the device, plus trace and gui, with numbered data-flow arrows. The header's own layer is drawn in the most detail (its internal parts, marked `◄── you are here`); other layers stay one box each. Utility headers such as `util/hash.h` mark which layers use them instead.
2. **What each layer does**: one or two lines per layer.
3. **This file**: which part of its layer the header is.
4. **Intuition**: a plain-language picture or analogy of how it works.
5. **Reading order**: which declarations to read first.

`sim/device.h` is the reference example. Below the block, comment as usual: a short paragraph before an important type or function when it helps, occasional inline notes, nothing exhaustive. Each `tests/test_*.cpp` opens with a short comment saying what the file proves, which layer it tests and how to run only it. `.cpp` files get no extra comments.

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

## Worktrees (Orca)

Worktrees are managed by Orca. The repo is registered as `tickrt`.

- Create: `orca worktree create --repo name:tickrt --name <type>-<short-name> --no-parent` (lands in `~/orca/workspaces/tickrt/<name>` on branch `Boy1ngChen/<name>`).
- List: `orca worktree list --repo name:tickrt`; overview of agents: `orca worktree ps`.
- Remove: `orca worktree rm --worktree path:<path>` (removes the checkout and its branch).
- The Orca CLI occasionally hangs; wrap calls as `perl -e 'alarm 60; exec @ARGV' orca ...`.
- Never switch branches in the main checkout `/Users/BoyingChen/Projects/tickrt`; it stays on `main`.

## Workflow for every change

1. **Worktree first.** Before modifying anything, create a fresh Orca worktree from an up-to-date `main`.
2. **Clarify.** Use `superpowers:brainstorming` to discuss requirements. Once they are fully clarified, write the spec.
3. **Choose a track.**
   - Simple requirement: implement directly, add or update tests, run the full test suite, verify the result, then go to step 7.
   - Complex requirement: continue with step 4.
4. **Plan.** Write a detailed plan with `superpowers:writing-plans`. Mark which tasks are independent (disjoint files, no ordering) so they can run in parallel.
5. **Codex plan review.** Run the `codex-plan-review` skill with the absolute spec and plan paths. It reviews in a fresh read-only Codex session (`gpt-6.1-sol`, `xhigh`) through the official Codex plugin, fixes every P0 and P1, stops after at most three rounds, and ends with a digest of no more than five sentences. Hand the final plan and the digest to the user and wait for approval before executing.
6. **Execute and Codex diff review.**
   - Execute the plan, either in this session or in parallel through Orca orchestration (next section), and run all tests.
   - Run the `codex-diff-review` skill against `origin/main` with the absolute spec and plan paths. It fixes every P0 and P1 in at most three rounds and stops to ask the user if any remain.
   - When the diff matches, give the user the verification steps it produced and wait for their confirmation. Each hand-off also gives, per PR, a `code <worktree path>` command (the user reviews commits in VS Code's Source Control Graph) and a file map: every changed file with one plain-Chinese line on what it is.

Both review skills come from the private `Boy1ngChen/agent-skills` repository and are installed globally in `~/.claude/skills/`. Their review logs go to `docs/superpowers/reviews/`, which stays untracked.
7. **Finish.** Push the branch, open a PR with `gh`, squash-merge it, delete the remote and local branch, and remove the worktree.

## Explanations

The user learns the codebase layer by layer from HTML artifacts written by a separate explainer session in the main checkout. Workers never write explanations. After the last PR of an architecture layer is merged, the coordinator gives the user a paste-ready explainer prompt for that layer.

## Parallel execution with Orca orchestration

Use it when an approved plan has at least two independent tasks. Keep strictly sequential tasks, or tasks that touch the same files, in one worker.

**Coordinator** (the session that owns the plan, running in the main checkout):

1. Split the plan into waves of independent tasks. Give each worker one task, or one dependency chain of tasks (e.g. Task 7 → 8). Never group independent tasks in one worker just to balance load: each worker opens exactly one PR, and unrelated tasks would end up in one squash commit.
2. `orca orchestration run-create --objective "<feature>: <plan path>"`.
3. For each task: `orca orchestration worker-start --spec "<spec>" --task-title "<title>" --worktree new-top-level --name <type>-<short-name> --base-branch origin/main --agent claude`. The spec must be self-contained: the task text copied from the plan, the absolute spec and plan paths, the files the worker owns, what it must not touch, and the acceptance tests.
4. Wait in the background: `orca orchestration check --wait --types "worker_done,escalation,question" --timeout-ms 900000`. A timeout is only a checkpoint; wait again.
5. Answer questions with `orca orchestration reply --id <msg-id> --body "..."`; peek at progress with `orca orchestration worker-read --dispatch <id> --limit 15`. Escalate to the user only what needs their decision.
6. On `worker_done`: check the PR, collect the worker's proposed CLAUDE.md changes, then `orca orchestration worker-release --dispatch <id>`.
7. After the user has verified, squash-merge PRs in dependency order. Within a wave, merge bottom-up by architecture layer (sim/hw → kernels → runtime → trace → script → session → gui), so `main` reads layer by layer even though the work ran in parallel. After each merge, tell the workers still running: `orca orchestration send --type status ... "main moved: git fetch && git rebase origin/main"`.
8. Land collected CLAUDE.md changes in a `docs(claude): ...` PR, then remove the merged worktrees with `orca worktree rm`.

**Worker** (a session started by `worker-start`; Orca injects the reporting commands into its prompt):

- Work only inside your own worktree. Never edit the main checkout; you may read the spec and plan there by absolute path.
- Do only your task. Follow TDD and run the full test suite before reporting.
- Run `codex-diff-review` yourself with your task sections as the scope, and fix until no P0 or P1 remains. Put its summary and verification steps in your `worker_done` report.
- Make one commit per task with the plan's commit message; review fixes follow as separate commits. Push your branch and open one PR for your task or chain, but never merge it; the coordinator and the user do that.
- Ask the coordinator with `orchestration ask` instead of guessing whenever a decision is needed.
- Do not edit `CLAUDE.md` unless your task is about it; put proposed changes in your `worker_done` summary instead.
- When told that `main` moved, rebase onto `origin/main`, re-run the tests and push.
- `orchestration send --type` accepts only: status, dispatch, worker_done, merge_ready, escalation, handoff, decision_gate, question, heartbeat.
