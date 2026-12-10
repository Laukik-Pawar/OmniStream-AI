import os
from flask import Flask
from werkzeug.middleware.proxy_fix import ProxyFix
from flask_session import Session
from redis import Redis
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass
from app.config import config_dict



def create_app(config_name=None):
    """Flask application factory."""
    config_name = config_name or os.getenv('APP_ENV', 'production')
    app = Flask(__name__, instance_relative_config=True)
    app.config.from_object(config_dict[config_name])
    if os.getenv('TRUST_NGINX_PROXY', 'false').lower() == 'true':
        app.wsgi_app = ProxyFix(app.wsgi_app, x_proto=1)
    secret = os.getenv("FLASK_SECRET_KEY")
    if not secret or len(secret) < 32 or secret in {"super-secret-default-key", "a-secure-development-key-123"}:
        raise RuntimeError("Set a strong FLASK_SECRET_KEY (at least 32 characters).")
    app.secret_key = secret
    app.config.update(
        SESSION_TYPE="redis",
        SESSION_REDIS=Redis.from_url(os.getenv("REDIS_URL", "redis://redis:6379/0")),
        SESSION_COOKIE_NAME="omnistream_session_v1",
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=os.getenv("ALLOW_INSECURE_OAUTH", "false").lower() != "true",
        SESSION_PERMANENT=False,
    )
    Session(app)
    try:
        os.makedirs(app.instance_path, exist_ok=True)
    except OSError:
        pass

    # Register Blueprints ONLY ONCE
    from app.blueprints.auth import auth_bp
    from app.blueprints.dashboard import dashboard_bp
    from app.blueprints.views import views_bp
    
    app.register_blueprint(auth_bp, url_prefix='/api/auth')
    app.register_blueprint(dashboard_bp, url_prefix='/api/dashboard')
    app.register_blueprint(views_bp)
    
    @app.route('/health')
    def health_check():
        return {"status": "healthy", "environment": config_name}

    return app