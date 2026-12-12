import os
import uuid
import secrets
import psycopg2
from psycopg2.extras import Json
from flask import Blueprint, session, request, redirect, url_for, jsonify, current_app
try:
    from google_auth_oauthlib.flow import Flow
except ImportError:
    Flow = None
import praw
from googleapiclient.discovery import build

if os.getenv('ALLOW_INSECURE_OAUTH', 'false').lower() == 'true':
    os.environ['OAUTHLIB_INSECURE_TRANSPORT'] = '1'
else:
    os.environ.pop('OAUTHLIB_INSECURE_TRANSPORT', None)
auth_bp = Blueprint('auth', __name__)

# --- CONFIGURATION ---
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
CLIENT_SECRETS_FILE = os.path.join(BASE_DIR, "client_secret.json")
YOUTUBE_SCOPES = ['https://www.googleapis.com/auth/youtube.readonly']

REDDIT_CLIENT_ID = os.environ.get('REDDIT_CLIENT_ID')
REDDIT_CLIENT_SECRET = os.environ.get('REDDIT_CLIENT_SECRET')
REDDIT_USER_AGENT = 'web:omnistream-ai:v1.0'


def get_db_connection():
    return psycopg2.connect(os.environ.get('DATABASE_URL'))


def save_credentials_to_db(user_identifier: str, platform: str, credentials_dict: dict):
    """Upserts OAuth tokens for any user."""
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute("""
                    INSERT INTO user_oauth_tokens (user_identifier)
                    VALUES (%s)
                    ON CONFLICT (user_identifier) DO NOTHING;
                """, (user_identifier,))

                if platform == 'youtube':
                    cursor.execute("""
                        UPDATE user_oauth_tokens
                        SET youtube_token = %s, last_updated = CURRENT_TIMESTAMP
                        WHERE user_identifier = %s;
                    """, (Json(credentials_dict), user_identifier))
                elif platform == 'reddit':
                    cursor.execute("""
                        UPDATE user_oauth_tokens
                        SET reddit_token = %s, last_updated = CURRENT_TIMESTAMP
                        WHERE user_identifier = %s;
                    """, (Json(credentials_dict), user_identifier))
            conn.commit()
    except Exception as e:
        current_app.logger.warning("OAuth credential persistence failed")
        raise


# --- YOUTUBE ROUTES ---
@auth_bp.route('/youtube/login')
def youtube_login():
    owner = session.get('user_identifier')
    if not owner or owner == 'youtube_user' or (session.get('reddit_credentials') or {}).get('username') != owner:
        return redirect(url_for('auth.reddit_login'))
    if Flow is None:
        return "google-auth-oauthlib is not installed", 500

    flow = Flow.from_client_secrets_file(
        CLIENT_SECRETS_FILE,
        scopes=YOUTUBE_SCOPES,
        redirect_uri=url_for('auth.oauth2callback', _external=True)
    )
    authorization_url, state = flow.authorization_url(
        access_type='offline',
        include_granted_scopes='true',
        prompt='consent'               # forces refresh_token
    )
    session['state'] = state
    session['youtube_oauth_owner'] = owner
    return redirect(authorization_url)


@auth_bp.route('/oauth2callback')
def oauth2callback():
    state = session.pop('state', None)
    owner = session.pop('youtube_oauth_owner', None)
    if not owner or owner == 'youtube_user' or owner != session.get('user_identifier') or (session.get('reddit_credentials') or {}).get('username') != owner:
        return 'Connect Reddit first.', 403
    if not state or state != request.args.get('state'):
        return "State mismatch. CSRF attempt detected.", 400

    flow = Flow.from_client_secrets_file(
        CLIENT_SECRETS_FILE,
        scopes=YOUTUBE_SCOPES,
        state=state,
        redirect_uri=url_for('auth.oauth2callback', _external=True)
    )
    flow.fetch_token(authorization_response=request.url)
    credentials = flow.credentials

    credentials_dict = {
        'token': credentials.token,
        'refresh_token': credentials.refresh_token,
        'token_uri': credentials.token_uri,
        'client_id': credentials.client_id,
        'client_secret': credentials.client_secret,
        'scopes': credentials.scopes
    }

    try:
        youtube = build('youtube', 'v3', credentials=credentials, cache_discovery=False)
        channels = youtube.channels().list(part='id', mine=True).execute().get('items', [])
        if len(channels) != 1 or not channels[0].get('id'):
            return 'Unable to verify a unique YouTube channel.', 400
        if not credentials.refresh_token:
            return 'Reconnect YouTube to grant offline access.', 400
        credentials_dict['channel_id'] = channels[0]['id']
    except Exception:
        current_app.logger.warning('YouTube channel verification failed')
        return 'Unable to verify YouTube account. Please reconnect.', 502

    user_identifier = owner
    try:
        save_credentials_to_db(user_identifier, 'youtube', credentials_dict)
    except Exception:
        return 'Unable to save YouTube connection. Please retry.', 503
    session['user_identifier'] = user_identifier
    session['youtube_credentials'] = credentials_dict

    return redirect(url_for('views.dashboard'))


# --- REDDIT ROUTES ---
@auth_bp.route('/reddit/login')
def reddit_login():
    reddit = praw.Reddit(
        client_id=REDDIT_CLIENT_ID,
        client_secret=REDDIT_CLIENT_SECRET,
        redirect_uri=url_for('auth.reddit_callback', _external=True),
        user_agent=REDDIT_USER_AGENT
    )
    state = str(uuid.uuid4())
    session['reddit_state'] = state
    auth_url = reddit.auth.url(
        scopes=['history', 'identity', 'read'],
        state=state,
        duration='permanent'
    )
    return redirect(auth_url)


@auth_bp.route('/reddit/callback')
def reddit_callback():
    state = request.args.get('state')
    expected = session.pop('reddit_state', None)
    if not state or not expected or state != expected:
        return jsonify({'error': 'State mismatch. CSRF attempt detected.'}), 400

    code = request.args.get('code')
    if not code:
        return jsonify({'error': 'Authorization denied.'}), 400

    reddit_init = praw.Reddit(
        client_id=REDDIT_CLIENT_ID,
        client_secret=REDDIT_CLIENT_SECRET,
        redirect_uri=url_for('auth.reddit_callback', _external=True),
        user_agent=REDDIT_USER_AGENT
    )

    refresh_token = reddit_init.auth.authorize(code)

    reddit_auth = praw.Reddit(
        client_id=REDDIT_CLIENT_ID,
        client_secret=REDDIT_CLIENT_SECRET,
        refresh_token=refresh_token,
        user_agent=REDDIT_USER_AGENT
    )
    username = reddit_auth.user.me().name

    credentials_dict = {
        'username': username,
        'refresh_token': refresh_token
    }

    if not username or username == 'youtube_user':
        return 'Unsupported account identity.', 403
    from contextlib import closing
    try:
        with closing(get_db_connection()) as conn:
            with conn.cursor() as cursor:
                cursor.execute("SELECT 1 FROM account_deletion_requests WHERE lower(user_identifier)=lower(%s)", (username,))
                if cursor.fetchone():
                    session.clear()
                    return 'This account is unavailable. Contact support.', 403
    except Exception:
        current_app.logger.warning("Account status verification failed")
        return 'Account status unavailable.', 503
    try:
        with closing(get_db_connection()) as conn:
            with conn:
                with conn.cursor() as cursor:
                    cursor.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", ("account-delete:" + username.lower(),))
                    cursor.execute("SELECT 1 FROM account_deletion_requests WHERE lower(user_identifier)=lower(%s)", (username,))
                    if cursor.fetchone():
                        session.clear()
                        return 'This account is unavailable. Contact support.', 403
                    cursor.execute("""
                        INSERT INTO users (reddit_username, reddit_refresh_token)
                        VALUES (%s, %s)
                        ON CONFLICT (reddit_username)
                        DO UPDATE SET reddit_refresh_token = EXCLUDED.reddit_refresh_token
                    """, (username, refresh_token))
                    cursor.execute("""
                        INSERT INTO user_oauth_tokens (user_identifier, reddit_token)
                        VALUES (%s, %s)
                        ON CONFLICT (user_identifier) DO UPDATE
                        SET reddit_token = EXCLUDED.reddit_token, last_updated = CURRENT_TIMESTAMP
                    """, (username, Json(credentials_dict)))
    except Exception:
        current_app.logger.warning("Reddit account persistence failed")
        session.clear()
        return 'Unable to connect account. Please retry.', 503

    interface = current_app.session_interface
    interface.redis.delete(interface.key_prefix + session.sid)
    session.clear()
    session.sid = secrets.token_urlsafe(32)
    session['reddit_credentials'] = credentials_dict
    session['user_identifier'] = username
    return redirect(url_for('views.dashboard'))


@auth_bp.route('/status')
def status():
    return jsonify({
        'youtube_connected': 'youtube_credentials' in session,
        'reddit_connected': 'reddit_credentials' in session,
        'user_identifier': session.get('user_identifier')
    })

@auth_bp.route('/logout', methods=['POST'])
def logout():
    if request.headers.get('Origin') != request.host_url.rstrip('/'):
        return jsonify({'error': 'Invalid origin'}), 403
    interface = current_app.session_interface
    interface.redis.delete(interface.key_prefix + session.sid)
    session.clear()
    return redirect(url_for('views.index'), code=303)
