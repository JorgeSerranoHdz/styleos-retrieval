"""Read an OpenAI key from Terminal and store it without the macOS prompt limit."""

import getpass
import hmac
import re
import subprocess
import sys
import warnings

SECURITY = "/usr/bin/security"


def save(key: str, account: str, service: str) -> None:
    value = key.encode("ascii")
    # security -i reads the hex payload from a pipe, keeping it out of argv.
    # The account and service are fixed labels supplied by the launcher.
    command = (
        f'add-generic-password -U -a "{account}" -s "{service}" -X {value.hex()}\n'
    )
    saved = subprocess.run(
        [SECURITY, "-i"], input=command.encode(), capture_output=True, check=False
    )
    if saved.returncode:
        raise SystemExit("No se pudo guardar la clave en el Llavero.")
    readback = subprocess.run(
        [SECURITY, "find-generic-password", "-a", account, "-s", service, "-w"],
        capture_output=True,
        check=False,
    )
    if readback.returncode or not hmac.compare_digest(
        value, readback.stdout.rstrip(b"\n")
    ):
        raise SystemExit("El Llavero no devolvió la clave completa.")


def main() -> None:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            key = getpass.getpass("Pega tu clave de API de OpenAI completa: ").strip()
    except (EOFError, getpass.GetPassWarning, KeyboardInterrupt):
        raise SystemExit("Se necesita un Terminal con entrada oculta.") from None
    if not re.fullmatch(r"sk-[A-Za-z0-9_-]+", key):
        raise SystemExit(
            "La entrada no tiene el formato de una clave de API de OpenAI."
        )
    save(key, sys.argv[1], sys.argv[2])
    print("Clave guardada y comprobada en el Llavero.")


if __name__ == "__main__":
    main()
