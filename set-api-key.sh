#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
test -f x1_rua/config.py
umask 077
case ${1:-glm} in
    glm) provider=智谱; file=.bigmodel-key ;;
    gpt) provider=OpenAI; file=.openai-key ;;
    *) echo "用法：./set-api-key.sh [glm|gpt]"; exit 1 ;;
esac
read -r -s -p "粘贴 $provider API Key，回车保存（输入隐藏，留空取消）：" key
echo
[[ -n $key ]] || exit 0
[[ $key != *[[:space:]]* ]] || { echo '密钥含空白字符，未保存。'; exit 1; }
tmp=$(mktemp "$file.XXXXXXXX")
trap 'rm -f -- "$tmp"' EXIT
printf '%s\n' "$key" > "$tmp"
mv -fT -- "$tmp" "$file"
echo "$provider API Key 已保存，下次加载 RUA 环境时生效。"
