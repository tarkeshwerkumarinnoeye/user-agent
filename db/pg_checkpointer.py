import atexit
import os
from pathlib import Path
from dotenv import load_dotenv
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from langgraph.checkpoint.postgres import PostgresSaver

load_dotenv()

_pool: ConnectionPool | None = None
_checkpointer: PostgresSaver | None = None


def get_checkpointer() -> PostgresSaver:
    """Initializes and returns a singleton PostgresSaver with Aiven SSL verification."""
    global _pool, _checkpointer

    if _checkpointer is None:
        db_uri = os.environ.get("AIVEN_POSTGRES_URI")
        if not db_uri:
            raise ValueError("AIVEN_POSTGRES_URI environment variable is not set.")

        cert_path = os.environ.get("AIVEN_SSL_CERT_PATH", "certs/ca.pem")
        resolved_cert = Path(cert_path).resolve()
        if not resolved_cert.exists():
            raise FileNotFoundError(
                f"Aiven CA certificate not found at: {resolved_cert}"
            )

        _pool = ConnectionPool(
            conninfo=db_uri,
            min_size=1,
            max_size=10,
            kwargs={
                "autocommit": True,
                "prepare_threshold": 0,
                "row_factory": dict_row,
                # "sslmode": "verify-ca",
                "sslrootcert": str(resolved_cert),
            },
        )
        atexit.register(_pool.close)

        _checkpointer = PostgresSaver(_pool)
        _checkpointer.setup()

    return _checkpointer
