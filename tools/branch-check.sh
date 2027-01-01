#!/usr/bin/env bash
# **No branch on the remote without an open pull request.**
#
# The rule is the owner's, and it is the one that keeps coming back: a branch that no pull request carries is a
# change nobody reviews and a name nobody owns. Deleting them by hand is a cleanup, not a rule; this is the rule.
#
# The check reads the remote and asks GitHub which pull requests are open. A head branch that is not the default
# branch and not the head of an open pull request fails it. It fails on a real case rather than passing quietly:
# a run that could not read the branches, or could not read the pull requests, exits red instead of green, because
# a guard that answers "no orphans" from an empty list is a guard that says nothing.
#
# **The one re-read, and why it is there.** A branch and its pull request are two writes, and an agent that pushes
# then opens the request has a window of a few seconds in which the branch is real and the request is not there
# yet. GitHub's API can also answer from a sixty-second cache. So a first read that finds an orphan is repeated
# once after ten seconds, and only the second read decides. A branch that is still alone after that is alone.
#
#   tools/branch-check.sh            in the repository, with origin already fetched
#
# Environment: GH_TOKEN (or GITHUB_TOKEN) for the pull-request list, and REPO (owner/name) to name it. In Actions
# both come from the workflow: `github.token` and `github.repository`.

set -euo pipefail

REPO="${REPO:-$(git config --get remote.origin.url | sed -E 's#.*github\.com[:/]([^/]+/[^/.]+)(\.git)?#\1#')}"
TOKEN="${GH_TOKEN:-${GITHUB_TOKEN:-}}"
if [ -z "$TOKEN" ]; then
  echo "::error::no token: the pull-request list cannot be read, so no branch can be called an orphan"
  exit 2
fi

# **The branches, from the remote itself.** A local branch list is what one clone happens to have fetched.
heads="$(git ls-remote --heads origin | sed 's#.*refs/heads/##' | sort)"
if [ -z "$heads" ]; then
  echo "::error::the remote returned no branches: this is not a clean repository, it is a failed read"
  exit 2
fi

# **The open pull requests, every page of them.** `--paginate` so the answer is the whole list and not its first
# thirty; a truncated list reads every branch past the first page as an orphan. A repository with no open pull
# request is a legitimate answer and reads as an empty list; a failure to read it is not, and `set -e` above is
# what makes that red.
open_now() {
  gh api "repos/$REPO/pulls?state=open&per_page=100" --paginate -q '.[].head.ref' | sort -u
}

default="${DEFAULT_BRANCH:-main}"
orphans_of() { comm -23 <(printf '%s\n' "$heads") <(printf '%s\n' "$1" "$default" | sort -u); }

open="$(open_now)"
orphans="$(orphans_of "$open")"
if [ -n "$orphans" ]; then
  sleep 10
  open="$(open_now)"
  orphans="$(orphans_of "$open")"
fi

echo "BRANCHES|repo $REPO|heads $(printf '%s\n' "$heads" | grep -c .)|open pull requests $(printf '%s\n' "$open" | grep -c . || true)|default $default|measured"
if [ -n "$orphans" ]; then
  while IFS= read -r branch; do
    [ -n "$branch" ] || continue
    echo "::error::$branch is on the remote and no open pull request carries it"
  done <<< "$orphans"
  echo "BRANCHES|orphans $(printf '%s\n' "$orphans" | grep -c .)|a branch without a pull request is a change nobody reviews"
  exit 1
fi
echo "BRANCHES|orphans 0|every branch on the remote is the default branch or the head of an open pull request|clean"
