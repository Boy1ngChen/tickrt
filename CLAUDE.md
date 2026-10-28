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

## Worktrees (Orca)

Worktrees are managed by Orca. The repo is registered as `tickrt`.

- Create: `orca worktree create --repo name:tickrt --name <type>-<short-name> --no-parent` (lands in `~/orca/workspaces/tickrt/<name>` on branch `<name>`).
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
5. **Codex plan review.**
   - Use the official Codex plugin: the Agent tool with `subagent_type: "codex:codex-rescue"`, read-only (no `--write`), `--model gpt-6.1-sol --effort xhigh`. Give it the absolute spec and plan paths and ask for issues ranked P0 / P1 / P2, each with the plan section it refers to.
   - Fix every P0 and P1; fix P2 when it is worth it. Re-review. At most three review rounds; stop early once no P0 or P1 remains.
   - Then hand the final plan to the user, together with a digest of the Codex feedback in no more than five sentences. Wait for approval before executing.
6. **Execute and Codex diff review.**
   - Execute the plan, either in this session or in parallel through Orca orchestration (next section), and run all tests.
   - Run Codex again with the same tool and settings, read-only, asking whether the branch diff against `main` matches the plan and spec, with findings ranked P0 / P1 / P2.
   - Fix confirmed problems and re-run the review, at most three rounds; if problems remain, stop and ask the user.
   - When the diff matches, give the user concrete verification steps and wait for their confirmation.
7. **Finish.** Push the branch, open a PR with `gh`, squash-merge it, delete the remote and local branch, and remove the worktree.

## Parallel execution with Orca orchestration

Use it when an approved plan has at least two independent tasks. Keep strictly sequential tasks, or tasks that touch the same files, in one worker.

**Coordinator** (the session that owns the plan, running in the main checkout):

1. Split the plan into waves of independent tasks. One worker per task or per small group of related tasks.
2. `orca orchestration run-create --objective "<feature>: <plan path>"`.
3. For each task: `orca orchestration worker-start --spec "<spec>" --task-title "<title>" --worktree new-top-level --name <type>-<short-name> --base-branch origin/main --agent claude`. The spec must be self-contained: the task text copied from the plan, the absolute spec and plan paths, the files the worker owns, what it must not touch, and the acceptance tests.
4. Wait in the background: `orca orchestration check --wait --types "worker_done,escalation,question" --timeout-ms 900000`. A timeout is only a checkpoint; wait again.
5. Answer questions with `orca orchestration reply --id <msg-id> --body "..."`; peek at progress with `orca orchestration worker-read --dispatch <id> --limit 15`. Escalate to the user only what needs their decision.
6. On `worker_done`: check the PR, collect the worker's proposed CLAUDE.md changes, then `orca orchestration worker-release --dispatch <id>`.
7. After the user has verified, squash-merge PRs in dependency order. After each merge, tell the workers still running: `orca orchestration send --type status ... "main moved: git fetch && git rebase origin/main"`.
8. Land collected CLAUDE.md changes in a `docs(claude): ...` PR, then remove the merged worktrees with `orca worktree rm`.

**Worker** (a session started by `worker-start`; Orca injects the reporting commands into its prompt):

- Work only inside your own worktree. Never edit the main checkout; you may read the spec and plan there by absolute path.
- Do only your task. Follow TDD and run the full test suite before reporting.
- Run the Codex diff review yourself (step 6 above) and fix until no P0 or P1 remains, at most three rounds.
- Push your branch and open a PR, but never merge it; the coordinator does that.
- Ask the coordinator with `orchestration ask` instead of guessing whenever a decision is needed.
- Do not edit `CLAUDE.md` unless your task is about it; put proposed changes in your `worker_done` summary instead.
- When told that `main` moved, rebase onto `origin/main`, re-run the tests and push.
- `orchestration send --type` accepts only: status, dispatch, worker_done, merge_ready, escalation, handoff, decision_gate, question, heartbeat.
