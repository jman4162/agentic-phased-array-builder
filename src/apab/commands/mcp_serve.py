"""apab mcp serve command — start the MCP server."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def cmd_mcp_serve(args: argparse.Namespace) -> None:
    """Start the APAB MCP server.

    The workspace (where tools read and write files) is, in order: the
    config's ``project.workspace``, resolved against the config file's
    directory when relative; ``$APAB_WORKSPACE``; a per-user data
    directory. MCP clients such as Claude Desktop start servers with an
    arbitrary working directory (often ``/``), so the working directory is
    never used without a config.
    """
    from apab.core.config import load_config
    from apab.core.workspace import output_root, set_output_context, user_data_root
    from apab.mcp.server import create_server, run_server

    config_path = Path(args.config)
    if config_path.exists():
        config = load_config(config_path)
        workspace = Path(config.project.workspace)
        if not workspace.is_absolute():
            config.project.workspace = str(config_path.resolve().parent / workspace)
        create_server(config=config)
    else:
        create_server()
        env_root = os.environ.get("APAB_WORKSPACE")
        set_output_context(Path(env_root) if env_root else user_data_root())

    root = output_root()
    root.mkdir(parents=True, exist_ok=True)

    transport = args.transport
    if transport == "http":
        transport = "streamable-http"

    # stderr: under the stdio transport, stdout carries JSON-RPC messages.
    print(
        f"[apab mcp serve] Starting MCP server (transport={transport}); workspace: {root}",
        file=sys.stderr,
    )
    run_server(transport=transport)
