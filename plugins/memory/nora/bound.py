# //// Neoffice — added file (no upstream equivalent): one call to Nora's memory in flight per process (M3, V3-9).
"""The bound of the ``nora`` memory provider's calls in flight: ONE per process.

The gateway builds a memory manager and a provider per agent, so per session (agent_init.py): a bound held by the
provider instance would let N sessions keep N web workers of Frappe busy for the memory. This module is imported by
its absolute name (``plugins.memory.nora.bound``); the plugin loader execs a provider's sibling modules once and keeps
them in ``sys.modules``, so every provider instance of the process shares the one semaphore below, whatever loaded it.

It holds nothing of a profile: no address, no person, no text. ``NO_BRIDGE_SAID`` only remembers which Hermes homes
already logged that they have no bridge to nora, so that the log says it once per process and per home.
"""

from __future__ import annotations

import threading

# The one place: prefetch takes it without waiting (taken = "busy"), a tool waits for it a little.
GATE = threading.Semaphore(1)

# The Hermes homes whose missing bridge (address or token) was already logged in this process.
NO_BRIDGE_SAID: set = set()
NO_BRIDGE_LOCK = threading.Lock()
