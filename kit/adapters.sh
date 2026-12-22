#!/usr/bin/env bash
# Run from the deployment directory on each TP rank. Never replace a live adapter.
set -euo pipefail
case ${1:-} in
    fetch|check) mode=$1 ;;
    *) echo 'Usage: bash adapters.sh fetch|check [adapter-root]' >&2; exit 2 ;;
esac
root=${2:-adapters}
if [[ $mode == fetch ]]; then mkdir -p "$root"; fi

provision() (
    name=$1 url=$2 dest="$root/$1"
    dir=$dest
    if [[ $mode == fetch && ! -e $dest ]]; then
        dir=$(mktemp -d "$root/.$name.XXXXXXXX")
        trap 'rm -rf -- "$dir"' EXIT
        mkdir "$dir/core" "$dir/coda"
    fi
    while read -r hash file; do
        if [[ $dir != "$dest" ]]; then
            curl --fail --silent --show-error --location --proto '=https' --max-time 300 "$url/$file" -o "$dir/$file"
        fi
        printf '%s  %s\n' "$hash" "$file" | (cd "$dir" && sha256sum --quiet -c -)
    done
    if [[ $dir != "$dest" ]]; then
        mv -T --no-clobber "$dir" "$dest"
        [[ ! -e $dir ]] || { echo "$dest appeared during fetch" >&2; exit 1; }
        trap - EXIT
    fi
    printf '%s verified\n' "$name"
)

provision tiny-erc1 https://huggingface.co/JordiHugging/spark-ds41f-loop-adapter/resolve/84e121c178a6e9f4eb021f259cec765e4ee3d0ac/checkpoints/tiny-erc1 <<'SHA'
44c8253a6fef681b72994b029c0102c208524dc47ef2c04b71f7020b85ce8e47  loop.json
3c21d890fe3cf4cbda92895a23460886760a4b28f2e1d356ef6123764b360114  entry.safetensors
25784f60018a2dfab656c4083208fb5f3200521870b98eeb066b83de1f53a7ec  core/adapter_config.json
6634ae408a1aeacbf60fa99e5fcec11b873cf432bd9913d5bbd7be466683d133  core/adapter.safetensors
ccd472455087aa3c313cfb7d4707685aaafb6e796757752c1acc1ad741c1334d  coda/adapter_config.json
97c720c1b36d1c4ef7e836fb8f8590b184651290ec8980ab6ace5db3c2e9d898  coda/adapter.safetensors
SHA
provision loop-1214 https://huggingface.co/mixture88/DeepSeek-V4.1-Flash-1214-Loop/resolve/5e234edc344766c26495f7d7dce4173c83219d79 <<'SHA'
f7ff424da6069037e3fc8e03f5dd7e62bdff62354fd87cfd13b639bee64fa05a  loop.json
7f9c92d1bfb6e670954fdfe664c3041dd8fed10f23dcad5ab86d4402df0ae826  entry.safetensors
ab4046463fcb2e99b0d78b21479cc483042029f67e19493ad7b6f52e35eb3971  core/adapter_config.json
616d0e83d78b604624ee26b6bc3ea5156dee2056728abadf7b7aaa1c64d3a96d  core/adapter.safetensors
db2c42ef3ae3f06e9adf541f77010d7868e8587d92aa22c75af058899f442007  coda/adapter_config.json
779fe3de66832ec3d8f4329b1a6a2fc26f34b352ab1f3ab29bdaf256e50fea0d  coda/adapter.safetensors
SHA
