#!/bin/sh
# Keep the API key in Keychain and expose it only to the launched command.
set -eu

service='StyleOS OpenAI API'
account='OPENAI_API_KEY'

case "${1:-}" in
    save)
        if [ "$#" -ne 1 ]; then
            printf '%s\n' 'Usage: sh scripts/with_openai_key.sh save' >&2
            exit 2
        fi
        script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
        exec "$script_dir/../.venv/bin/python" "$script_dir/save_openai_key.py" "$account" "$service"
        ;;
    check|run)
        action=$1
        shift
        if { [ "$action" = check ] && [ "$#" -ne 0 ]; } ||
            { [ "$action" = run ] && [ "$#" -eq 0 ]; }; then
            printf '%s\n' 'Usage: sh scripts/with_openai_key.sh check | run COMMAND [ARGS...]' >&2
            exit 2
        fi
        if ! OPENAI_API_KEY=$(/usr/bin/security find-generic-password -a "$account" -s "$service" -w) ||
            [ -z "$OPENAI_API_KEY" ]; then
            printf '%s\n' 'No se pudo leer la clave de StyleOS en el Llavero.' >&2
            exit 1
        fi
        if [ "$action" = check ]; then
            printf '%s\n' 'Clave de StyleOS disponible en el Llavero.'
        else
            export OPENAI_API_KEY
            exec "$@"
        fi
        ;;
    *)
        printf '%s\n' 'Usage: sh scripts/with_openai_key.sh save | check | run COMMAND [ARGS...]' >&2
        exit 2
        ;;
esac
