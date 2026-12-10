#!/usr/bin/env bash
set -euo pipefail

base=$(git rev-parse HEAD)
pinned=$(cat tests/openapi-ref)
prefix="automation/response-spec-${pinned:0:12}"
run_url="$GITHUB_SERVER_URL/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID"
kind=$(jq -r .kind <<< "$PROPOSAL")
pr=$(gh api --method GET --paginate --slurp "repos/$GITHUB_REPOSITORY/pulls" -f state=open -f base="$BASE" -F per_page=100 |
  jq -c --arg repo "$GITHUB_REPOSITORY" --arg prefix "$prefix" \
    'first(.[][] | select(.head.repo.full_name == $repo and (.head.ref == $prefix or (.head.ref | startswith($prefix + "-"))))) // empty')
number=$(jq -r .number <<< "$pr")
if [[ "$kind" == quiet && -z "$number" && "$FOR_RELEASE" != true ]]; then
  exit 0
fi
branch=$(jq -r .head.ref <<< "$pr")
# A closed PR's branch may still hold someone's work. Start a new one in that case.
branch=${branch:-"$prefix-$GITHUB_RUN_ID-${GITHUB_RUN_ATTEMPT:-1}"}
old_body=$(jq -r '.body // ""' <<< "$pr")
signature=$(printf '%s\n%s\n' "$REF" "$PROPOSAL" | git hash-object --stdin)
if [[ "$(git ls-remote origin "refs/heads/$BASE" | cut -f1)" != "$base" ]]; then
  echo 'The base branch advanced during verification. The next run will use its new revision.'
  exit 0
fi

bot_mail='41898282+github-actions[bot]@users.noreply.github.com'
git config user.name 'github-actions[bot]'
git config user.email "$bot_mail"
parents=(-p "$base")
previous=''
managed=true
if [[ -n "$(git ls-remote --heads origin "refs/heads/$branch")" ]]; then
  git fetch --no-tags origin "refs/heads/$branch"
  previous=$(git rev-parse FETCH_HEAD)
  parents=(-p "$previous")
  # Only rebuild a tree we published. A maintainer's edits stay on their branch.
  marker=$(git show -s --format='%(trailers:key=Response-update-tree,valueonly)' "$previous")
  if [[ "$marker" != "$(git rev-parse "$previous^{tree}")" || "$(git show -s --format=%ce "$previous")" != "$bot_mail" ]]; then
    managed=false
    if [[ -n "$number" && "$(git show "$previous:tests/openapi-ref")" == "$REF" ]]; then
      exit 0
    fi
    git read-tree "$previous"
  else
    if [[ -n "$number" && "$old_body" == *"<!-- response-spec $previous -->"* &&
          "$(git show -s --format='%(trailers:key=Response-update-plan,valueonly)' "$previous")" == "$signature" ]]; then
      exit 0
    fi
    if ! git merge-base --is-ancestor "$base" "$previous"; then parents+=(-p "$base"); fi
  fi
fi

title=$(jq -r .title <<< "$PROPOSAL")
note=''
if [[ "$managed" == false ]]; then
  note='The proposal branch has maintainer edits. This update preserves those edits and advances only the spec revision.'
  title=$(jq -r '.title // "tests: review response field changes"' <<< "${pr:-null}")
fi
pin_blob=$(printf '%s\n' "$REF" | git hash-object -w --stdin)
git update-index --cacheinfo "100644,$pin_blob,tests/openapi-ref"
tree=$(git write-tree)

commit=$previous
if [[ -z "$previous" || "$tree" != "$(git rev-parse "$previous^{tree}")" || ${#parents[@]} -gt 2 ]]; then
  if [[ -n "$number" && "$(jq -r .draft <<< "$pr")" == false ]]; then
    gh pr ready "$number" --undo
  fi
  message=(-m "Response-field check $run_url")
  if [[ "$managed" == true ]]; then
    message+=(-m "Response-update-tree: $tree"$'\n'"Response-update-plan: $signature")
  fi
  # Publish the prepared index with a fast-forward push. The working directory always holds trusted base code.
  commit=$(git commit-tree "$tree" "${parents[@]}" -m "$title" "${message[@]}")
  git push origin "$commit:refs/heads/$branch"
elif [[ -n "$number" && "$old_body" == *"<!-- response-spec $commit -->"* ]]; then
  exit 0
fi

body="$RUNNER_TEMP/response-pr.md"
# Keep reviewer notes outside the generated section when refreshing an open PR.
prefix=${old_body%%'<!-- response-spec '*}
suffix=''
if [[ "$old_body" == *'<!-- /response-spec -->'* ]]; then
  suffix=${old_body#*'<!-- /response-spec -->'}
fi
{
  [[ -z "$prefix" ]] || printf '%s\n\n' "$prefix"
  printf '<!-- response-spec %s -->\n' "$commit"
  jq -r .body <<< "$PROPOSAL"
  [[ -z "$note" ]] || printf '\n%s\n' "$note"
  printf '\n[See the response-field check and test results](%s).\n<!-- /response-spec -->%s\n' "$run_url" "$suffix"
} > "$body"

if [[ -z "$number" ]]; then
  args=(--draft)
  if [[ -n "$REVIEWER" ]]; then args+=(--reviewer "$REVIEWER"); fi
  gh pr create --base "$BASE" --head "$branch" --title "$title" --body-file "$body" "${args[@]}"
else
  if [[ "$(gh pr view "$number" --json headRefOid --jq .headRefOid)" != "$commit" ]]; then
    echo 'The proposal branch advanced. Keeping the current review state.'
    exit 0
  fi
  gh pr edit "$number" --title "$title" --body-file "$body"
fi
