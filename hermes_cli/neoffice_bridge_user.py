# //// Neoffice — added file (no upstream equivalent): `hermes chat --bridge-user`, maintenance#4102.
"""Start a chat for a requesting person, passed to the tool servers with every neoffice-* call of the session.

The person is put in this process's environment, from which every session this client creates takes it
(``agent.session_client_env``: the first one, then ``/new``). Nothing runs when the running gateway cannot
hold the person.
"""
from __future__ import annotations

import asyncio
import os
import sys

from agent.session_client_env import BRIDGE_PERSON, names_a_person

CAPABILITY = "neoffice-bridge-user-v1"


def _refuse(message: str) -> None:
    print(f"Error: --bridge-user: {message}", file=sys.stderr)
    raise SystemExit(2)


async def _gateway_holds_a_person() -> bool:
    from hermes_cli import gateway_client

    async with gateway_client.connect_gateway() as client:
        described = await client.rpc("runtime.describe")
    return (CAPABILITY in described.get("capabilities", [])
            and "client_env" in described.get("session_create", {}).get("parameters", []))


def apply_bridge_user(args) -> None:
    """Honour ``--bridge-user`` for this launch, or stop it (exit 2). Without the flag, nothing happens."""
    person = getattr(args, "bridge_user", None)
    if person is None:
        return
    person = person.strip()
    if not names_a_person(person):
        _refuse("give an account (an e-mail address, or Administrator); nothing was run")
    if getattr(args, "resume", None) or getattr(args, "continue_last", None):
        _refuse("applies to a new session only (a resumed one keeps the person it was created for); nothing was run")
    try:
        holds = asyncio.run(_gateway_holds_a_person())
    except Exception as exc:  # health: allow BLE001 -- whatever the failure, the run must not start
        _refuse(f"the gateway could not be asked whether it can hold a person ({type(exc).__name__}); nothing was run")
    if not holds:
        _refuse("the running gateway cannot hold a person (restart it on this version); nothing was run")
    os.environ[BRIDGE_PERSON] = person
