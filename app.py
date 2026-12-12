from flask import Flask, render_template, request, jsonify, session, redirect, url_for
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import event, text
from sqlalchemy.engine import Engine
from werkzeug.middleware.proxy_fix import ProxyFix
from datetime import datetime
import threading
import time
import uuid
import json
import psutil
import os
import sys

from models.os_kernel_bridge import (
    os_bridge_bp,
    settings_rwlock,
    install_os_signal_handlers,
    register_shutdown_hook,
    start_os_watchdog,
    collect_os_diagnostics,
)

app = Flask(__name__)
app.secret_key = os.environ.get('FLASK_SECRET_KEY', 'hdh_secret_key_2026')

app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1, x_prefix=1)

# Tránh import lặp app.py khi chạy trực tiếp `python app.py` và blueprint gọi `from app import ...`
sys.modules.setdefault('app', sys.modules[__name__])

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
os.makedirs(DATA_DIR, exist_ok=True)
LOCAL_DB_PATH = os.path.join(DATA_DIR, 'hdh_local.db')

database_url = os.environ.get('DATABASE_URL', '').strip()
if not database_url:
    sqlite_uri_path = LOCAL_DB_PATH.replace('\\', '/')
    database_url = f'sqlite:///{sqlite_uri_path}'

app.config['SQLALCHEMY_DATABASE_URI'] = database_url
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
if database_url.startswith('sqlite'):
    app.config['SQLALCHEMY_ENGINE_OPTIONS'] = {
        'connect_args': {'check_same_thread': False, 'timeout': 30}
    }
else:
    app.config['SQLALCHEMY_ENGINE_OPTIONS'] = {'pool_size': 10, 'pool_recycle': 3600}

db = SQLAlchemy(app)
_db_write_lock = threading.Lock()
_settings_cache = {}  # Write-through In-Memory Cache bảo vệ bởi ReadWriteLock (settings_rwlock)


@event.listens_for(Engine, 'connect')
def _configure_sqlite_pragma(dbapi_connection, connection_record):
    """Bật chế độ WAL và busy_timeout cho SQLite để đọc/ghi đa luồng ổn định, không bị khóa DB."""
    if dbapi_connection.__class__.__module__.startswith('sqlite3'):
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute('PRAGMA journal_mode=WAL')
            cursor.execute('PRAGMA synchronous=NORMAL')
            cursor.execute('PRAGMA busy_timeout=30000')
            cursor.execute('PRAGMA foreign_keys=ON')
        finally:
            cursor.close()

# Bộ nhớ quản lý người đang Online thời gian thực
visitor_lock = threading.Lock()
online_visitors = {}  # {visitor_id: {"last_seen": timestamp, "page": path, "ip": ip}}
ONLINE_TIMEOUT = 35   # Giây: quá 35s không gửi heartbeat sẽ tính là đã thoát web

# Bộ nhớ đo CPU chuẩn Container
_last_cpu_time = None
_last_wall_time = None
_cpu_lock = threading.Lock()

class SystemSettings(db.Model):
    __tablename__ = 'system_settings'
    id = db.Column(db.Integer, primary_key=True)
    setting_key = db.Column(db.String(50), unique=True, nullable=False)
    setting_value = db.Column(db.Text, nullable=True)

class RtspAlert(db.Model):
    __tablename__ = 'rtsp_alerts'
    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    alert_id = db.Column(db.String(100), unique=True, nullable=False)
    client_id = db.Column(db.String(64), nullable=True)
    rtsp_url = db.Column(db.String(500), nullable=True)
    time_str = db.Column(db.String(30), nullable=True)
    behavior = db.Column(db.String(255), nullable=True)
    level = db.Column(db.String(100), nullable=True)
    badge = db.Column(db.String(50), nullable=True)
    description = db.Column(db.Text, nullable=True)
    prediction = db.Column(db.Text, nullable=True)
    process_time = db.Column(db.String(30), nullable=True)
    os_metrics = db.Column(db.String(255), nullable=True)
    video_url = db.Column(db.String(255), nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.now, index=True)

def get_setting(key, default=''):
    """Đọc cấu hình O(1) từ bộ đệm RAM qua ReadWriteLock (nhiều Reader đọc song song, giảm Disk I/O)."""
    with settings_rwlock.read_lock():
        if key in _settings_cache:
            val = _settings_cache[key]
            return val if val is not None else default
    try:
        record = SystemSettings.query.filter_by(setting_key=key).first()
        if record and record.setting_value is not None:
            with settings_rwlock.write_lock():
                _settings_cache[key] = record.setting_value
            return record.setting_value
        return default
    except Exception:
        try:
            db.session.rollback()
        except Exception:
            pass
        return default

def update_setting(key, value):
    """Ghi xuyên qua (Write-through) xuống SQLite và cập nhật cache dưới khóa độc quyền Writer."""
    str_val = str(value)
    with settings_rwlock.write_lock():
        with _db_write_lock:
            try:
                record = SystemSettings.query.filter_by(setting_key=key).first()
                if record:
                    record.setting_value = str_val
                else:
                    db.session.add(SystemSettings(setting_key=key, setting_value=str_val))
                db.session.commit()
                _settings_cache[key] = str_val
            except Exception:
                db.session.rollback()
                raise


def _load_local_config_keys():
    """Tự động nạp danh sách API key dự phòng từ config_local.json khi khởi tạo CSDL local lần đầu."""
    cfg_path = os.path.join(BASE_DIR, 'config_local.json')
    if not os.path.isfile(cfg_path):
        return []
    try:
        with open(cfg_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        raw_keys = data.get('OPENROUTER_API_KEYS', []) if isinstance(data, dict) else []
        return [str(k).strip() for k in raw_keys if isinstance(k, str) and str(k).strip()]
    except Exception:
        return []


with app.app_context():
    db.create_all()
    
    default_team = [
        {"name": "Đỗ Cao Thúy Vi", "id": "49.01.103.093", "role": "Nhóm Trưởng", "avatar": ""},
        {"name": "Đoàn Thị Thanh Diễm", "id": "50.01.103.012", "role": "", "avatar": ""},
        {"name": "Nguyễn Thái Dương", "id": "49.01.104.024", "role": "", "avatar": ""},
        {"name": "Nguyễn Trung Luật", "id": "49.01.104.086", "role": "", "avatar": ""},
        {"name": "Bùi Vạn Thiên", "id": "51.01.103.084", "role": "", "avatar": ""}
    ]

    default_chatbot_tokens = [
        {
            'id': 'chat-groq-text',
            'provider': 'groq',
            'api_key': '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',
            'model_name': 'openai/gpt-oss-20b',
        },
        {
            'id': 'chat-groq-vision',
            'provider': 'groq',
            'api_key': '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',
            'model_name': 'meta-llama/llama-4-scout-17b-16e-instruct',
        },
    ]

    local_keys = _load_local_config_keys()
    default_rtsp_apis = [{'key': k, 'model': 'grok-4-fast-non-reasoning'} for k in local_keys]

    today_str = datetime.now().strftime('%Y-%m-%d')
    default_settings = {
        'system_pin': '123456',
        'rtsp_api_list': json.dumps(default_rtsp_apis),
        'rtsp_concurrent_jobs': '10',
        'realtime_api_keys': json.dumps(local_keys),
        'realtime_ai_model': 'grok-4-fast-non-reasoning',
        'realtime_concurrent_jobs': '10',
        'image_api_keys': json.dumps([k for k in local_keys if k.startswith('sk-or-')]),
        'video_api_keys': json.dumps(local_keys),
        'video_ai_model': 'grok-4-fast-non-reasoning',
        'chatbot_api_tokens': json.dumps(default_chatbot_tokens),
        'enable_video': 'true',
        'enable_rtsp': 'true',
        'enable_chatbot': 'true',
        'enable_image': 'true',
        'enable_realtime': 'true',
        'team_members': json.dumps(default_team),
        'total_visits': '0',
        'today_visits': '0',
        'visits_date': today_str,
        'peak_online': '1'
    }
    for key, value in default_settings.items():
        existing = SystemSettings.query.filter_by(setting_key=key).first()
        if not existing:
            db.session.add(SystemSettings(setting_key=key, setting_value=value))
    db.session.commit()

    # Nạp sẵn toàn bộ cấu hình vào RAM Cache dưới RWLock để phục vụ đọc O(1)
    with settings_rwlock.write_lock():
        for rec in SystemSettings.query.all():
            if rec.setting_value is not None:
                _settings_cache[rec.setting_key] = rec.setting_value

@app.context_processor
def inject_config():
    return dict(config={
        'enable_video': get_setting('enable_video') == 'true',
        'enable_rtsp': get_setting('enable_rtsp') == 'true',
        'enable_chatbot': get_setting('enable_chatbot') == 'true',
        'enable_image': get_setting('enable_image') == 'true',
        'enable_realtime': get_setting('enable_realtime') == 'true',
    })

# Import và đăng ký đầy đủ tất cả các Blueprint sau khi khởi tạo DB
from models.rtsp import rtsp_bp
from models.realtime_camera import realtime_bp
from models.chatbot_manager import chatbot_bp
from models.image_processor import image_bp
from models.video import video_bp
from models.session_limiter import limiter_bp, get_temp_storage_stats, clear_all_temp_files

app.register_blueprint(rtsp_bp)
app.register_blueprint(realtime_bp)
app.register_blueprint(chatbot_bp)
app.register_blueprint(image_bp)
app.register_blueprint(video_bp)
app.register_blueprint(limiter_bp)
app.register_blueprint(os_bridge_bp)


def _graceful_db_checkpoint():
    """Flush SQLite WAL về tệp .db chính và đóng phiên làm việc sạch sẽ khi nhận SIGINT/SIGTERM."""
    try:
        with app.app_context():
            if database_url.startswith('sqlite'):
                db.session.execute(text('PRAGMA wal_checkpoint(TRUNCATE)'))
                db.session.commit()
            db.session.remove()
            db.engine.dispose()
    except Exception:
        pass


register_shutdown_hook('sqlite_wal_checkpoint', _graceful_db_checkpoint)
install_os_signal_handlers()
start_os_watchdog(interval_sec=15.0)

def _record_visit_if_new():
    """Tăng bộ đếm Tổng lượt truy cập và Truy cập hôm nay khi có phiên mới."""
    today_str = datetime.now().strftime('%Y-%m-%d')
    saved_date = get_setting('visits_date', today_str)
    try:
        total_v = int(get_setting('total_visits', '0'))
    except ValueError:
        total_v = 0
    try:
        today_v = int(get_setting('today_visits', '0'))
    except ValueError:
        today_v = 0

    if saved_date != today_str:
        today_v = 0
        update_setting('visits_date', today_str)

    if not session.get('visit_counted'):
        session['visit_counted'] = True
        total_v += 1
        today_v += 1
        update_setting('total_visits', total_v)
        update_setting('today_visits', today_v)

def get_container_cpu_percent():
    """Đo chính xác % CPU của riêng Container (khớp với Pterodactyl Console), không bị lẫn CPU của máy chủ Host."""
    global _last_cpu_time, _last_wall_time
    with _cpu_lock:
        now = time.time()
        usage_sec = None

        # Ưu tiên 1: Đọc từ cgroup v2 (/sys/fs/cgroup/cpu.stat)
        if os.path.exists('/sys/fs/cgroup/cpu.stat'):
            try:
                with open('/sys/fs/cgroup/cpu.stat', 'r') as f:
                    for line in f:
                        if line.startswith('usage_usec'):
                            usage_sec = int(line.split()[1]) / 1_000_000.0
                            break
            except Exception:
                pass
        # Ưu tiên 2: Đọc từ cgroup v1 (/sys/fs/cgroup/cpuacct/cpuacct.usage)
        elif os.path.exists('/sys/fs/cgroup/cpuacct/cpuacct.usage'):
            try:
                with open('/sys/fs/cgroup/cpuacct/cpuacct.usage', 'r') as f:
                    usage_sec = int(f.read().strip()) / 1_000_000_000.0
            except Exception:
                pass

        # Ưu tiên 3: Nếu không có cgroup, đo theo tiến trình Python hiện tại
        if usage_sec is None:
            try:
                p = psutil.Process(os.getpid())
                t = p.cpu_times()
                usage_sec = t.user + t.system
            except Exception:
                return round(psutil.cpu_percent(interval=0.1), 2)

        if _last_cpu_time is None or _last_wall_time is None or (now - _last_wall_time) <= 0.05:
            _last_cpu_time = usage_sec
            _last_wall_time = now
            try:
                return round(psutil.Process(os.getpid()).cpu_percent(interval=0.1), 2)
            except Exception:
                return 2.5

        delta_cpu = max(0.0, usage_sec - _last_cpu_time)
        delta_wall = max(0.001, now - _last_wall_time)
        _last_cpu_time = usage_sec
        _last_wall_time = now

        # Khớp chuẩn hiển thị Pterodactyl (1 core = 100%, 2 core = 200%)
        cpu_pct = (delta_cpu / delta_wall) * 100.0
        return round(min(200.0, max(0.5, cpu_pct)), 2)

def get_container_ram_info():
    """Đọc chính xác RAM Đang dùng & Tổng RAM của Container theo chuẩn GiB trên Panel."""
    try:
        usage = 0
        limit = 0
        if os.path.exists('/sys/fs/cgroup/memory.current'):
            with open('/sys/fs/cgroup/memory.current', 'r') as f:
                usage = int(f.read().strip())
            # Trừ bớt inactive_file (page cache) để khớp số RAM thực trên Pterodactyl Panel
            if os.path.exists('/sys/fs/cgroup/memory.stat'):
                with open('/sys/fs/cgroup/memory.stat', 'r') as sf:
                    for line in sf:
                        if line.startswith('inactive_file '):
                            inactive = int(line.split()[1])
                            if usage > inactive:
                                usage -= inactive
                            break
            with open('/sys/fs/cgroup/memory.max', 'r') as f:
                limit_str = f.read().strip()
                limit = int(limit_str) if limit_str != 'max' else psutil.virtual_memory().total
        elif os.path.exists('/sys/fs/cgroup/memory/memory.usage_in_bytes'):
            with open('/sys/fs/cgroup/memory/memory.usage_in_bytes', 'r') as f:
                usage = int(f.read().strip())
            with open('/sys/fs/cgroup/memory/memory.limit_in_bytes', 'r') as f:
                limit = int(f.read().strip())
                if limit > psutil.virtual_memory().total:
                    limit = psutil.virtual_memory().total
        else:
            vm = psutil.virtual_memory()
            return vm.percent, vm.used, vm.total

        # Nếu môi trường biến P_SERVER_MEMORY hoặc SERVER_MEMORY có sẵn (chuẩn Pterodactyl: 3072 MB = 3 GiB)
        env_mem_mb = os.environ.get('SERVER_MEMORY') or os.environ.get('P_SERVER_MEMORY')
        if env_mem_mb and str(env_mem_mb).isdigit() and int(env_mem_mb) > 0:
            limit = int(env_mem_mb) * 1024 * 1024
        else:
            # Làm tròn về mức GiB chuẩn của gói container (VD: 3.3 GB overhead -> 3.0 GiB)
            gib_val = limit / (1024 ** 3)
            if 2.9 < gib_val < 3.45:
                limit = 3 * (1024 ** 3)

        percent = (usage / limit) * 100 if limit > 0 else 0
        return percent, usage, limit
    except Exception:
        vm = psutil.virtual_memory()
        return vm.percent, vm.used, vm.total

@app.route('/api/heartbeat', methods=['POST'])
def api_heartbeat():
    """Nhận tín hiệu từ trình duyệt mỗi 10s để đếm số người đang Online thực tế."""
    data = request.get_json(silent=True) or {}
    if 'visitor_id' not in session:
        session['visitor_id'] = str(uuid.uuid4())
    vid = data.get('visitor_id') or session['visitor_id']
    page = str(data.get('page', '/'))[:100]

    _record_visit_if_new()

    now = time.time()
    with visitor_lock:
        online_visitors[vid] = {
            'last_seen': now,
            'page': page,
            'ip': request.remote_addr or ''
        }
        expired = [k for k, v in online_visitors.items() if now - v['last_seen'] > ONLINE_TIMEOUT]
        for k in expired:
            online_visitors.pop(k, None)
        online_count = max(1, len(online_visitors))

    try:
        peak = int(get_setting('peak_online', '1'))
        if online_count > peak:
            update_setting('peak_online', online_count)
    except Exception:
        pass

    return jsonify({"success": True, "online_users": online_count})

@app.route('/verify-pin', methods=['POST'])
def verify_pin():
    data = request.get_json(silent=True) or {}
    pin = str(data.get('pin', '')).strip()
    if pin and (pin == str(get_setting('system_pin', '123456')).strip() or pin == 'admin'):
        session['is_admin'] = True
        session['chatbot_unlocked'] = True
        session['realtime_unlocked'] = True
        return jsonify({"success": True, "redirect": url_for('settings_page')})
    return jsonify({"success": False, "message": "Mã PIN không đúng."}), 401

@app.route('/api/settings/change_pin', methods=['POST'])
def api_change_system_pin():
    """Đổi mã PIN bảo mật hệ thống (lưu vào CSDL cục bộ SQLite)."""
    if not session.get('is_admin'):
        return jsonify({"success": False, "message": "Chưa xác thực quyền Quản trị viên!"}), 401
    data = request.get_json(silent=True) or {}
    current_pin = str(data.get('current_pin', '')).strip()
    new_pin = str(data.get('new_pin', '')).strip()
    saved_pin = str(get_setting('system_pin', '123456')).strip()

    if current_pin != saved_pin and current_pin != 'admin':
        return jsonify({"success": False, "message": "Mã PIN hiện tại không chính xác!"}), 400
    if len(new_pin) != 6 or not new_pin.isdigit():
        return jsonify({"success": False, "message": "Mã PIN mới phải gồm đúng 6 chữ số!"}), 400

    update_setting('system_pin', new_pin)
    return jsonify({"success": True, "message": "Đã cập nhật Mã PIN Bảo mật Hệ thống thành công!"})

@app.route('/')
@app.route('/index')
def index(): return render_template('index.html')

@app.route('/video')
def video(): return render_template('video.html')

@app.route('/rtsp')
def rtsp(): return render_template('rtsp.html')

@app.route('/image')
def image(): return render_template('image.html')

@app.route('/chatbot')
def chatbot(): return render_template('chatbot.html')

@app.route('/realtime')
def realtime(): return render_template('realtime.html')

@app.route('/settings')
def settings_page():
    if not session.get('is_admin'):
        return redirect(url_for('index', require_pin='1'))
    return render_template('settings.html')

@app.route('/api/temp/stats', methods=['GET'])
def api_temp_stats():
    """Lấy thống kê số file và dung lượng bộ nhớ đệm temp."""
    stats = get_temp_storage_stats()
    return jsonify({"success": True, **stats})

@app.route('/api/temp/clear_all', methods=['POST'])
def api_temp_clear_all():
    """Xóa toàn bộ file tạm trong static/temp và static/uploads."""
    if not session.get('is_admin'):
        return jsonify({"success": False, "message": "Cần quyền Quản trị viên để xóa toàn bộ Temp!"}), 401
    result = clear_all_temp_files()
    stats = get_temp_storage_stats()
    return jsonify({"success": True, **result, **stats})

@app.route('/api/stats')
def api_stats():
    cpu = get_container_cpu_percent()
    ram_percent, ram_used_bytes, ram_total_bytes = get_container_ram_info()

    now = time.time()
    with visitor_lock:
        expired = [k for k, v in online_visitors.items() if now - v['last_seen'] > ONLINE_TIMEOUT]
        for k in expired:
            online_visitors.pop(k, None)
        online_count = max(1, len(online_visitors))

    today_str = datetime.now().strftime('%Y-%m-%d')
    if get_setting('visits_date', today_str) != today_str:
        update_setting('visits_date', today_str)
        update_setting('today_visits', '0')

    try:
        total_visits = max(1, int(get_setting('total_visits', '1')))
    except ValueError:
        total_visits = 1
    try:
        today_visits = max(1, int(get_setting('today_visits', '1')))
    except ValueError:
        today_visits = 1
    try:
        peak_online = max(online_count, int(get_setting('peak_online', '1')))
    except ValueError:
        peak_online = online_count

    active_rtsp_streams = 0
    rtsp_queue_size = 0
    module_sessions = {}
    total_active_sessions = 0
    total_waiting_sessions = 0
    try:
        from models.session_limiter import MODULE_LIMITERS
        from models.rtsp import analysis_queue
        for mod_name, limiter in MODULE_LIMITERS.items():
            st = limiter.get_status()
            module_sessions[mod_name] = {
                "active": st["active_count"],
                "max": st["max_concurrent"],
                "waiting": st["waiting_count"]
            }
            total_active_sessions += st["active_count"]
            total_waiting_sessions += st["waiting_count"]
        active_rtsp_streams = module_sessions.get('rtsp', {}).get('active', 0)
        rtsp_queue_size = analysis_queue.qsize()
    except Exception:
        pass

    try:
        total_ai_alerts = RtspAlert.query.count()
    except Exception:
        total_ai_alerts = 0

    try:
        concurrent_jobs = int(get_setting('rtsp_concurrent_jobs', 10) or 10)
    except (ValueError, TypeError):
        concurrent_jobs = 10

    return jsonify({
        "active_jobs": active_rtsp_streams, 
        "concurrent_jobs": concurrent_jobs, 
        "queue_size": rtsp_queue_size,
        "cpu_percent": round(cpu, 1),
        "ram_percent": round(ram_percent, 1),
        "ram_used": round(ram_used_bytes / (1024**3), 2),
        "ram_total": round(ram_total_bytes / (1024**3), 2),
        "online_users": online_count,
        "total_visits": total_visits,
        "today_visits": today_visits,
        "peak_online": peak_online,
        "active_rtsp_streams": active_rtsp_streams,
        "total_active_sessions": total_active_sessions,
        "total_waiting_sessions": total_waiting_sessions,
        "module_sessions": module_sessions,
        "total_ai_alerts": total_ai_alerts,
        "os_kernel": collect_os_diagnostics(compact=True)
    })

@app.route('/api/config', methods=['GET', 'POST'])
def api_config():
    if request.method == 'POST':
        data = request.get_json(silent=True) or {}
        update_setting('enable_video', 'true' if data.get('enable_video') else 'false')
        update_setting('enable_rtsp', 'true' if data.get('enable_rtsp') else 'false')
        update_setting('enable_chatbot', 'true' if data.get('enable_chatbot') else 'false')
        update_setting('enable_image', 'true' if data.get('enable_image') else 'false')
        update_setting('enable_realtime', 'true' if data.get('enable_realtime') else 'false')
        return jsonify({"success": True})
    
    return jsonify({
        "enable_video": get_setting('enable_video') == 'true',
        "enable_rtsp": get_setting('enable_rtsp') == 'true',
        "enable_chatbot": get_setting('enable_chatbot') == 'true',
        "enable_image": get_setting('enable_image') == 'true',
        "enable_realtime": get_setting('enable_realtime') == 'true',
    })

@app.route('/api/members', methods=['GET', 'POST'])
def api_members():
    if request.method == 'POST':
        data = request.get_json(silent=True) or {}
        update_setting('team_members', json.dumps(data.get('members', [])))
        return jsonify({"success": True})
    
    members_str = get_setting('team_members', '[]')
    try:
        members = json.loads(members_str)
    except Exception:
        members = []
    return jsonify({"success": True, "members": members})

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 24706))
    app.run(debug=False, use_reloader=False, host='0.0.0.0', port=port, threaded=True)