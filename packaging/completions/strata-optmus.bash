# Bash completion for strata-optmus (P100 Strata Optmus X)

_strata_optmus_completions() {
  local cur prev cmd sub
  cur="${COMP_WORDS[COMP_CWORD]}"
  prev="${COMP_WORDS[COMP_CWORD-1]}"
  cmd="${COMP_WORDS[1]}"
  sub="${COMP_WORDS[2]}"

  if [[ ${COMP_CWORD} -eq 1 ]]; then
    COMPREPLY=( $(compgen -W "setup launch stop status doctor benchmark config logs version completion help --help --version" -- "${cur}") )
    return 0
  fi

  case "${prev}" in
    --kernel)
      COMPREPLY=( $(compgen -W "default xmad hfma2" -- "${cur}") )
      return 0
      ;;
    --profile)
      COMPREPLY=( $(compgen -W "p100-conservative stock p100-xmad p100-hfma2" -- "${cur}") )
      return 0
      ;;
    --mode)
      COMPREPLY=( $(compgen -W "server engine nemochonk" -- "${cur}") )
      return 0
      ;;
    --kv)
      COMPREPLY=( $(compgen -W "int8 q4_0 fp16 k8v4 fp8" -- "${cur}") )
      return 0
      ;;
    --suite)
      COMPREPLY=( $(compgen -W "cpu engine nemochonk" -- "${cur}") )
      return 0
      ;;
    --nvfp4-sm60)
      COMPREPLY=( $(compgen -W "off 1 gu down dequant" -- "${cur}") )
      return 0
      ;;
    --smem-grid|--smem-signs)
      COMPREPLY=( $(compgen -W "0 1 2 3" -- "${cur}") )
      return 0
      ;;
    --model|--pack|--tokenizer|--mtp|--engine-bin|--server-script|--save)
      COMPREPLY=( $(compgen -f -- "${cur}") )
      return 0
      ;;
  esac

  case "${cmd}" in
    setup)
      COMPREPLY=( $(compgen -W "--write-config --force --dry-run --json --help" -- "${cur}") )
      ;;
    launch)
      COMPREPLY=( $(compgen -W "--profile --mode --engine-bin --server-script --python --model --pack --tokenizer --mtp --model-name --gpu --context --kv --kv-grow --no-kv-grow --vram-reserve-mib --ram-keep-gib --resident-budget-gib --expert-cache --conversation-cache-mib --conversation-cache-slots --host --port --api-key --idle-unload --lazy --no-offline --kernel --smem-grid --smem-signs --prefill-fast --no-prefill-fast --half2-prefill --no-half2-prefill --hgemm-sm60 --attn-hfma2 --scores-hfma2 --q8-hfma2 --gr-q8 --no-gr-q8 --mtp-hc-q8 --mtp-penalty --mtp-penalty-temp --df2-hfma2 --df2-head-q4 --nvfp4-sm60 --nvfp4-avx2-packed --kq256 --foreground --dry-run --allow-root --json --help" -- "${cur}") )
      ;;
    stop)
      COMPREPLY=( $(compgen -W "--timeout --force --dry-run --json --help" -- "${cur}") )
      ;;
    status)
      COMPREPLY=( $(compgen -W "--json --help" -- "${cur}") )
      ;;
    doctor)
      COMPREPLY=( $(compgen -W "--strict --json --help" -- "${cur}") )
      ;;
    benchmark)
      COMPREPLY=( $(compgen -W "--suite --model --kernel --pp --tg --repeats --save --dry-run --json --help" -- "${cur}") )
      ;;
    config)
      if [[ ${COMP_CWORD} -eq 2 ]]; then
        COMPREPLY=( $(compgen -W "show get set unset validate init keys path --help" -- "${cur}") )
      elif [[ "${sub}" == "show" || "${sub}" == "validate" || "${sub}" == "keys" || "${sub}" == "path" ]]; then
        COMPREPLY=( $(compgen -W "--json --help" -- "${cur}") )
      elif [[ "${sub}" == "init" ]]; then
        COMPREPLY=( $(compgen -W "--force --dry-run --json --help" -- "${cur}") )
      elif [[ "${sub}" == "set" || "${sub}" == "unset" || "${sub}" == "get" ]]; then
        COMPREPLY=( $(compgen -W "--dry-run --json --help" -- "${cur}") )
      fi
      ;;
    logs)
      COMPREPLY=( $(compgen -W "--lines --follow --path --clear --dry-run --help" -- "${cur}") )
      ;;
    version)
      COMPREPLY=( $(compgen -W "--json --help" -- "${cur}") )
      ;;
    completion)
      COMPREPLY=( $(compgen -W "bash fish --help" -- "${cur}") )
      ;;
    help)
      COMPREPLY=( $(compgen -W "setup launch stop status doctor benchmark config logs version completion" -- "${cur}") )
      ;;
  esac
}

complete -F _strata_optmus_completions strata-optmus
