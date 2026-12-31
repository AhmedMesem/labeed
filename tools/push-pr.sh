#!/usr/bin/env bash
# **A branch and its draft pull request, in one command, because two commands is one command that gets forgotten.**
#
# The rule is the user's, from 17 December: no branch on the remote without a pull request. It was broken twice by
# pushing and opening the pull request as two separate steps - and a rule kept in a message is a rule nobody runs. So a
# branch takes this script to the remote instead: it refuses a commit that is not the account, it pushes, and it opens
# the draft pull request. If the pull request cannot be opened, it deletes the branch it just pushed and exits red, so
# "a branch with no pull request" is not a state this script can leave behind.
#
#   tools/push-pr.sh --title "keys: the cap goes" [--body-file /tmp/body.md] [--branch NAME] [--base main]
#
# The body is a file and not a flag: a paragraph passed through the shell arrives with its newlines eaten, and the body
# of a pull request here is a paragraph.
set -euo pipefail

# **The account, in the four addresses it has** - the verified mailbox, the two noreply forms GitHub gave it, and the
# user's own domain. The list is the same one `verify.yml` refuses against, because a push that the check would reject
# later is a push that should not have happened. `noreply@github.com` is the committer of a merge commit GitHub wrote,
# which this script never makes and never blocks.
account_name='AhmedMesem'
account_mail='ahmedabdulrasul777@gmail.com'
account_alternate='54547158+AhmedMesem@users.noreply.github.com'

# **The check a commit passes before it is allowed onto the remote.** An author of `agent@instinct.local` is not the
# account, and the history was rewritten twice to undo exactly that: the rewrite is the treatment, and this is the
# prevention. A commit that fails is not pushed - the script stops and prints the one command that resets the author.
account() {
  local range=$1 bad=0 sha author committer
  # **The addresses this repository has already been wrong about**, refused before the account list is read: an address
  # invented once gets added to the list of acceptable ones by the next person who reads it, and a blacklist cannot be
  # talked into that.
  local banned='^(agent@instinct\.(local|com)|ahmed@mesem\.dev|a@b)$'
  local ok='^(ahmedabdulrasul777@gmail\.com|54547158\+AhmedMesem@users\.noreply\.github\.com|ahmedmesem@users\.noreply\.github\.com)$'
  while IFS=$'\t' read -r sha author committer; do
    [ -n "$sha" ] || continue
    if printf '%s' "$author" | grep -Eq "$banned" || printf '%s' "$committer" | grep -Eq "$banned"; then
      echo "push-pr: $sha carries a banned identity: $author / $committer" >&2
      bad=$((bad + 1))
      continue
    fi
    if ! printf '%s' "$author" | grep -Eq "$ok"; then
      echo "push-pr: $sha is authored by $author, which is not the account" >&2
      bad=$((bad + 1))
    fi
    if ! printf '%s' "$committer" | grep -Eq "$ok" && [ "$committer" != 'noreply@github.com' ]; then
      echo "push-pr: $sha is committed by $committer, which is not the account" >&2
      bad=$((bad + 1))
    fi
  done < <(git log --format='%h%x09%ae%x09%ce' "$range")
  [ "$bad" -eq 0 ]
}

branch=$(git rev-parse --abbrev-ref HEAD)
base=main
title=''
body_file=''
while [ $# -gt 0 ]; do
  case "$1" in
    --title) title=${2:?--title wants a value}; shift 2 ;;
    --body-file) body_file=${2:?--body-file wants a path}; shift 2 ;;
    --branch) branch=${2:?--branch wants a name}; shift 2 ;;
    --base) base=${2:?--base wants a name}; shift 2 ;;
    *) echo "push-pr: unknown argument $1" >&2; exit 2 ;;
  esac
done

[ -n "$title" ] || { echo "push-pr: --title is required; a draft pull request with no title is a branch with a URL" >&2; exit 2; }
[ "$branch" != 'main' ] || { echo "push-pr: main moves by a merge, never by this script" >&2; exit 2; }

# **The base is the remote's, not the checkout's.** A local `main` that is behind widens the range silently: it did, and
# the check then reported a commit that had been on the remote for an hour as if this branch were carrying it. The fetch
# is the fix, and `origin/$base` is what the range is measured from.
git fetch --quiet origin "+refs/heads/$base:refs/remotes/origin/$base"
range="origin/$base..$branch"

# **The author is set here and not inherited.** Every agent's sandbox has its own home, so a `git config` one agent ran
# is not one the next one has; the identity is passed on the commit instead of hoped for in a file. The script does not
# make commits, so this is only what the amend below prints.
if ! account "$range"; then
  echo "push-pr: nothing was pushed. Reset the author on every commit with:" >&2
  echo "  git rebase --exec 'git commit --amend --no-edit --reset-author' origin/$base" >&2
  echo "  (git config --global user.name '$account_name'; git config --global user.email '$account_mail')" >&2
  exit 1
fi

git push -u origin "$branch"

body=$(mktemp)
if [ -n "$body_file" ]; then
  cat "$body_file" > "$body"
else
  git log -1 --format=%B "$branch" > "$body"
fi

url=''
if command -v gh >/dev/null 2>&1; then
  url=$(gh pr create --draft --base "$base" --head "$branch" --title "$title" --body-file "$body" 2>/dev/null || true)
else
  token=${GITHUB_TOKEN:-${GH_TOKEN:-}}
  repo=$(git config --get remote.origin.url | sed -e 's#.*github\.com[:/]##' -e 's#\.git$##')
  payload=$(mktemp)
  jq -n --arg t "$title" --arg h "$branch" --arg b "$base" --rawfile body "$body" \
    '{title: $t, head: $h, base: $b, draft: true, body: $body}' > "$payload"
  answer=$(curl -sS -X POST -H "Authorization: token $token" \
    -H 'Accept: application/vnd.github+json' \
    "https://api.github.com/repos/$repo/pulls" --data-binary "@$payload" || true)
  url=$(printf '%s' "$answer" | jq -r '.html_url // empty' 2>/dev/null || true)
  if [ -z "$url" ]; then
    # A pull request that already exists is the outcome this script wants, not a failure: ask for it by head.
    url=$(curl -sS -H "Authorization: token $token" \
      "https://api.github.com/repos/$repo/pulls?state=open&head=$(printf '%s' "$repo" | cut -d/ -f1):$branch" \
      | jq -r '.[0].html_url // empty' 2>/dev/null || true)
  fi
fi

if [ -z "$url" ]; then
  echo "push-pr: the branch went up and no pull request could be opened, so the branch comes back down" >&2
  git push origin --delete "$branch" || echo "push-pr: and the delete failed; the branch is on the remote with no pull request" >&2
  exit 1
fi

echo "push-pr: $branch is on the remote with its draft pull request: $url"
