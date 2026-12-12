import os
from flask import Flask, session, request, jsonify, redirect, url_for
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
        SESSION_COOKIE_NAME="omnistream_session_v2",
        SESSION_USE_SIGNER=True,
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
    
    @app.context_processor
    def account_feature_flags():
        return {"account_deletion_enabled": os.getenv("ENABLE_ACCOUNT_DELETION", "false").lower() == "true"}

    @app.before_request
    def protect_private_routes():
        endpoint = request.endpoint or ""
        if session.get("user_identifier") and endpoint != "auth.logout" and os.getenv("ENABLE_ACCOUNT_DELETION", "false").lower() == "true":
            import psycopg2
            from contextlib import closing
            try:
                with closing(psycopg2.connect(os.environ["DATABASE_URL"], connect_timeout=3)) as conn:
                    with conn.cursor() as cursor:
                        cursor.execute("SELECT 1 FROM account_deletion_requests WHERE lower(user_identifier)=lower(%s)", (session["user_identifier"],))
                        deleted = cursor.fetchone()
                if deleted:
                    session.clear()
                    return redirect(url_for("views.index"), code=303)
            except Exception:
                return jsonify({"error": "Account status unavailable"}), 503
        if endpoint not in {"views.dashboard", "views.api_recommendations"} and not endpoint.startswith("dashboard."):
            return
        owner = session.get("user_identifier")
        creds = session.get("reddit_credentials")
        if not isinstance(owner, str) or not owner or owner.lower() == "youtube_user" or not isinstance(creds, dict) or creds.get("username") != owner:
            if endpoint == "views.dashboard":
                return redirect(url_for("auth.reddit_login"))
            return jsonify({"error": "Not authenticated"}), 401
        if request.method == "POST" and request.headers.get("Origin") != request.host_url.rstrip("/"):
            return jsonify({"error": "Invalid origin"}), 403

    @app.after_request
    def protect_private_responses(response):
        if request.path != "/health" and not request.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store, private"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.route('/health')
    def health_check():
        return {"status": "healthy", "environment": config_name}

    return app