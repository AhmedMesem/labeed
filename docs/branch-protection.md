# The protection on `main`, and the two settings that are not optional

`main` is protected. A change lands through a pull request, the checks below have to pass, and the branch has to be up to
date with `main` before it merges. Force-pushes and deletion are refused.

```
required_status_checks.strict   = true
required_status_checks.contexts = ["build, suite, clippy", "the identity the commits carry"]
enforce_admins                  = true
allow_force_pushes              = false
allow_deletions                 = false
```

A required check is named after the **job** that reports it, not after a step inside that job. Both names above were read
off a real run's `check-runs` before they were added here, because a required check no job sends is a pull request that
waits forever.

## `enforce_admins` stays `true`

It was set to `true` on 1 January 2027, after a test rather than a reading of the settings. With it `false`, a push
straight at `main` **went through**, and GitHub said so in the same breath:

```
remote: Bypassed rule violations for refs/heads/main:
remote: - 2 of 2 required status checks are expected.
```

The account that owns the rules is the account that pushes here, so with that flag off the rules did not apply to
anybody. With it `true` the same push is refused with `protected branch hook declined`, and a pull request whose check is
still running cannot be merged either (`Required status check "build, suite, clippy" is queued`).

Turning the flag back to `false` looks like relaxing a rule for yourself. It is not: it makes everything above advisory
for the only account that ever writes to this repository.

## Force-push and deletion stay blocked

`allow_force_pushes = false` and `allow_deletions = false`, so history cannot be rewritten from a clone. The commit
identity was rewritten twice on 31 December; both times `main` was force-pushed, and both times from a clone, by the
account itself. That is the shape of the one legitimate exception: the protection is lifted for the length of the
rewrite and put back the moment it is pushed, and the rewrite is verified first - same tree (`git diff` empty), same
commit count, and a tag pushed to the remote before anything moves.

The tags left by those rewrites (`pre-identity-rewrite`, `pre-rewrite-2026-12-30` in `instinct-memory`) are the way back.
They are not deleted.
