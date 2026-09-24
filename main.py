import sys
from pathlib import Path

# Add services/api-gateway to sys.path so it can be run seamlessly from root
current_dir = Path(__file__).resolve().parent
gateway_dir = current_dir / "services" / "api-gateway"
if str(gateway_dir) not in sys.path:
    sys.path.insert(0, str(gateway_dir))

from app.main import app  # noqa: E402

__all__ = ["app"]