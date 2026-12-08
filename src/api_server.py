import lib.net
import lib.clients
import lib.http_session
import lib.transport
import lib.session
import os
from a2wsgi import WSGIMiddleware
from mangum import Mangum
from api import create_app

app = create_app()
handler = Mangum(WSGIMiddleware(app))

if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "0").lower() in ("1", "true", "yes")
    app.run(host="0.0.0.0", port=5050, debug=debug_mode)

