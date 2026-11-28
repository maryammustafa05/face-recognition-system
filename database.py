"""
database.py - PostgreSQL database operations
"""

import psycopg2
import psycopg2.extras
import json
import os
from datetime import datetime
from config import DB_HOST, DB_PORT, DB_NAME, DB_USER, DB_PASSWORD


def get_connection():
    conn = psycopg2.connect(
        host=DB_HOST, port=DB_PORT,
        dbname=DB_NAME, user=DB_USER, password=DB_PASSWORD
    )
    return conn


def initialize_database():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS companies (
            id           SERIAL PRIMARY KEY,
            company_id   VARCHAR(50) UNIQUE NOT NULL,
            name         VARCHAR(200) NOT NULL,
            description  TEXT DEFAULT '',
            address      TEXT DEFAULT '',
            contact      VARCHAR(100) DEFAULT '',
            is_active    BOOLEAN DEFAULT TRUE,
            created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS admins (
            id           SERIAL PRIMARY KEY,
            username     VARCHAR(100) UNIQUE NOT NULL,
            password     VARCHAR(255) NOT NULL,
            company_id   VARCHAR(50) DEFAULT NULL,
            is_super     BOOLEAN DEFAULT FALSE,
            created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS persons (
            id            SERIAL PRIMARY KEY,
            person_id     VARCHAR(50) NOT NULL,
            company_id    VARCHAR(50) NOT NULL,
            name          VARCHAR(200) NOT NULL,
            department    VARCHAR(100) DEFAULT '',
            image_path    TEXT DEFAULT '',
            face_encoding TEXT NOT NULL,
            is_active     BOOLEAN DEFAULT TRUE,
            registered_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(person_id, company_id)
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS face_angles (
            id            SERIAL PRIMARY KEY,
            person_id     VARCHAR(50) NOT NULL,
            company_id    VARCHAR(50) NOT NULL,
            face_encoding TEXT NOT NULL,
            angle_label   VARCHAR(50) DEFAULT 'front',
            image_path    TEXT DEFAULT '',
            added_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS cameras (
            id           SERIAL PRIMARY KEY,
            camera_id    VARCHAR(50) NOT NULL,
            company_id   VARCHAR(50) NOT NULL,
            name         VARCHAR(200) NOT NULL,
            location     VARCHAR(200) NOT NULL,
            rtsp_url     TEXT NOT NULL,
            description  TEXT DEFAULT '',
            camera_type  VARCHAR(50) DEFAULT 'IP Camera',
            is_active    BOOLEAN DEFAULT TRUE,
            added_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(camera_id, company_id)
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS recognition_logs (
            id               SERIAL PRIMARY KEY,
            company_id       VARCHAR(50) NOT NULL,
            person_id        VARCHAR(50) DEFAULT 'UNKNOWN',
            person_name      VARCHAR(200) DEFAULT 'Unknown Person',
            department       VARCHAR(100) DEFAULT '',
            camera_id        VARCHAR(50) DEFAULT '',
            camera_name      VARCHAR(200) DEFAULT '',
            camera_location  VARCHAR(200) DEFAULT '',
            status           VARCHAR(20) DEFAULT 'Unknown',
            confidence       REAL DEFAULT 0.0,
            snapshot_path    TEXT DEFAULT '',
            recognized_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS pending_approvals (
            id               SERIAL PRIMARY KEY,
            company_id       VARCHAR(50) NOT NULL,
            snapshot_path    TEXT NOT NULL,
            face_encoding    TEXT NOT NULL,
            camera_name      VARCHAR(200) DEFAULT '',
            camera_location  VARCHAR(200) DEFAULT '',
            status           VARCHAR(20) DEFAULT 'pending',
            detected_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cursor.execute("CREATE INDEX IF NOT EXISTS idx_logs_company ON recognition_logs(company_id)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_logs_person ON recognition_logs(person_id)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_logs_date ON recognition_logs(recognized_at)")

    conn.commit()
    conn.close()
    print("[DB] PostgreSQL initialized successfully.")


def dict_from_row(row, cursor):
    if row is None:
        return None
    columns = [desc[0] for desc in cursor.description]
    return dict(zip(columns, row))


def rows_to_dicts(rows, cursor):
    if not rows:
        return []
    columns = [desc[0] for desc in cursor.description]
    return [dict(zip(columns, row)) for row in rows]


# ═══════════════════════════════════════════════════════════════════════════════
# COMPANY
# ═══════════════════════════════════════════════════════════════════════════════

def create_company(company_id, name, description="", address="", contact=""):
    conn = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("""
            INSERT INTO companies (company_id, name, description, address, contact)
            VALUES (%s, %s, %s, %s, %s)
        """, (company_id, name, description, address, contact))
        conn.commit()
        return True, f"✅ Company '{name}' created!"
    except psycopg2.IntegrityError:
        conn.rollback()
        return False, f"⚠️ Company ID '{company_id}' already exists."
    except Exception as e:
        conn.rollback()
        return False, f"❌ Error: {str(e)}"
    finally:
        conn.close()


def get_all_companies():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM companies WHERE is_active=TRUE ORDER BY created_at DESC")
    rows = rows_to_dicts(cursor.fetchall(), cursor)
    conn.close()
    return rows


def get_company(company_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM companies WHERE company_id=%s", (company_id,))
    row = dict_from_row(cursor.fetchone(), cursor)
    conn.close()
    return row


def update_company(company_id, name, description, address, contact):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        UPDATE companies SET name=%s, description=%s, address=%s, contact=%s
        WHERE company_id=%s
    """, (name, description, address, contact, company_id))
    conn.commit()
    conn.close()


def delete_company(company_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("UPDATE companies SET is_active=FALSE WHERE company_id=%s", (company_id,))
    conn.commit()
    conn.close()


# ═══════════════════════════════════════════════════════════════════════════════
# ADMIN AUTH
# ═══════════════════════════════════════════════════════════════════════════════

def seed_admin(username, password, is_super=True):
    import bcrypt
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT id FROM admins WHERE username=%s", (username,))
    if not cursor.fetchone():
        hashed = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
        cursor.execute("""
            INSERT INTO admins (username, password, is_super)
            VALUES (%s, %s, %s)
        """, (username, hashed, is_super))
        conn.commit()
    conn.close()


def verify_admin(username, password):
    import bcrypt
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM admins WHERE username=%s", (username,))
    row = dict_from_row(cursor.fetchone(), cursor)
    conn.close()
    if not row:
        return False, False, None
    try:
        valid = bcrypt.checkpw(password.encode(), row["password"].encode())
    except Exception:
        valid = row["password"] == password
    return valid, row["is_super"], row["company_id"]


def create_company_admin(username, password, company_id):
    import bcrypt
    conn = get_connection()
    cursor = conn.cursor()
    try:
        hashed = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
        cursor.execute("""
            INSERT INTO admins (username, password, company_id, is_super)
            VALUES (%s, %s, %s, FALSE)
        """, (username, hashed, company_id))
        conn.commit()
        return True, "✅ Admin created!"
    except psycopg2.IntegrityError:
        conn.rollback()
        return False, "⚠️ Username already exists."
    except Exception as e:
        conn.rollback()
        return False, f"❌ Error: {str(e)}"
    finally:
        conn.close()


# ═══════════════════════════════════════════════════════════════════════════════
# CAMERAS
# ═══════════════════════════════════════════════════════════════════════════════

def add_camera(camera_id, company_id, name, location, rtsp_url,
               description="", camera_type="IP Camera"):
    conn = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("""
            INSERT INTO cameras
                (camera_id, company_id, name, location, rtsp_url, description, camera_type)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
        """, (camera_id, company_id, name, location, rtsp_url, description, camera_type))
        conn.commit()
        return True, f"✅ Camera '{name}' added!"
    except psycopg2.IntegrityError:
        conn.rollback()
        return False, f"⚠️ Camera ID already exists."
    except Exception as e:
        conn.rollback()
        return False, f"❌ Error: {str(e)}"
    finally:
        conn.close()


def get_company_cameras(company_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT * FROM cameras WHERE company_id=%s AND is_active=TRUE
        ORDER BY added_at DESC
    """, (company_id,))
    rows = rows_to_dicts(cursor.fetchall(), cursor)
    conn.close()
    return rows


def update_camera(camera_id, company_id, name, location, rtsp_url, description, camera_type):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        UPDATE cameras SET name=%s, location=%s, rtsp_url=%s,
        description=%s, camera_type=%s
        WHERE camera_id=%s AND company_id=%s
    """, (name, location, rtsp_url, description, camera_type, camera_id, company_id))
    conn.commit()
    conn.close()


def delete_camera(camera_id, company_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        UPDATE cameras SET is_active=FALSE
        WHERE camera_id=%s AND company_id=%s
    """, (camera_id, company_id))
    conn.commit()
    conn.close()


# ═══════════════════════════════════════════════════════════════════════════════
# PERSONS
# ═══════════════════════════════════════════════════════════════════════════════

def register_person(person_id, company_id, name, department, image_path, face_encoding):
    conn = get_connection()
    cursor = conn.cursor()
    try:
        encoding_json = json.dumps(
            face_encoding.tolist() if hasattr(face_encoding, 'tolist') else list(face_encoding)
        )
        cursor.execute("""
            INSERT INTO persons
                (person_id, company_id, name, department, image_path, face_encoding)
            VALUES (%s, %s, %s, %s, %s, %s)
        """, (person_id, company_id, name, department, image_path, encoding_json))

        cursor.execute("""
            INSERT INTO face_angles
                (person_id, company_id, face_encoding, angle_label, image_path)
            VALUES (%s, %s, %s, 'front', %s)
        """, (person_id, company_id, encoding_json, image_path))

        conn.commit()
        return True, f"✅ '{name}' registered!"
    except psycopg2.IntegrityError:
        conn.rollback()
        return False, f"⚠️ Person ID '{person_id}' already exists."
    except Exception as e:
        conn.rollback()
        return False, f"❌ Error: {str(e)}"
    finally:
        conn.close()


def get_company_persons(company_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT * FROM persons WHERE company_id=%s AND is_active=TRUE
        ORDER BY registered_at DESC
    """, (company_id,))
    rows = rows_to_dicts(cursor.fetchall(), cursor)
    conn.close()
    return rows


def update_person(person_id, company_id, name, department):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        UPDATE persons SET name=%s, department=%s
        WHERE person_id=%s AND company_id=%s
    """, (name, department, person_id, company_id))
    conn.commit()
    conn.close()


def soft_delete_person(person_id, company_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        UPDATE persons SET is_active=FALSE
        WHERE person_id=%s AND company_id=%s
    """, (person_id, company_id))
    conn.commit()
    conn.close()


def add_face_angle(person_id, company_id, face_encoding, angle_label, image_path=""):
    conn = get_connection()
    cursor = conn.cursor()
    try:
        encoding_json = json.dumps(
            face_encoding.tolist() if hasattr(face_encoding, 'tolist') else list(face_encoding)
        )
        cursor.execute("""
            INSERT INTO face_angles
                (person_id, company_id, face_encoding, angle_label, image_path)
            VALUES (%s, %s, %s, %s, %s)
        """, (person_id, company_id, encoding_json, angle_label, image_path))
        conn.commit()
        return True, f"✅ '{angle_label}' angle added!"
    except Exception as e:
        conn.rollback()
        return False, f"❌ Error: {str(e)}"
    finally:
        conn.close()


def get_face_angles(person_id, company_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT * FROM face_angles
        WHERE person_id=%s AND company_id=%s
        ORDER BY added_at ASC
    """, (person_id, company_id))
    rows = rows_to_dicts(cursor.fetchall(), cursor)
    conn.close()
    return rows


def load_company_face_encodings(company_id):
    import numpy as np
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT fa.face_encoding, fa.angle_label,
               p.person_id, p.name, p.department, p.image_path
        FROM face_angles fa
        JOIN persons p ON fa.person_id=p.person_id AND fa.company_id=p.company_id
        WHERE p.company_id=%s AND p.is_active=TRUE
        ORDER BY p.person_id, fa.added_at
    """, (company_id,))
    rows = rows_to_dicts(cursor.fetchall(), cursor)
    conn.close()

    encodings, metadata = [], []
    for row in rows:
        try:
            enc = np.array(json.loads(row["face_encoding"]))
            encodings.append(enc)
            metadata.append({
                "person_id":  row["person_id"],
                "name":       row["name"],
                "department": row["department"],
                "image_path": row["image_path"],
            })
        except Exception as e:
            print(f"[DB] Encoding error: {e}")

    print(f"[DB] Loaded {len(encodings)} encoding(s) for company {company_id}")
    return encodings, metadata


# ═══════════════════════════════════════════════════════════════════════════════
# LOGS
# ═══════════════════════════════════════════════════════════════════════════════

def add_recognition_log(company_id, person_id, person_name, department,
                        camera_id, camera_name, camera_location,
                        status, confidence=0.0, snapshot_path=""):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO recognition_logs
            (company_id, person_id, person_name, department,
             camera_id, camera_name, camera_location,
             status, confidence, snapshot_path)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """, (company_id, person_id, person_name, department,
          camera_id, camera_name, camera_location,
          status, confidence, snapshot_path))
    conn.commit()
    conn.close()


def get_recent_log_time(company_id, person_id, camera_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT recognized_at FROM recognition_logs
        WHERE company_id=%s AND person_id=%s AND camera_id=%s
        ORDER BY recognized_at DESC LIMIT 1
    """, (company_id, person_id, camera_id))
    row = cursor.fetchone()
    conn.close()
    return row[0] if row else None


def get_company_logs(company_id, date_filter=None, status_filter=None,
                     person_filter=None, camera_filter=None,
                     location_filter=None, limit=500):
    conn = get_connection()
    cursor = conn.cursor()

    query = "SELECT * FROM recognition_logs WHERE company_id=%s"
    params = [company_id]

    if date_filter:
        query += " AND DATE(recognized_at) = %s"
        params.append(date_filter)
    if status_filter and status_filter != "All":
        query += " AND status = %s"
        params.append(status_filter)
    if person_filter and person_filter != "All":
        query += " AND person_name = %s"
        params.append(person_filter)
    if camera_filter and camera_filter != "All":
        query += " AND camera_name = %s"
        params.append(camera_filter)
    if location_filter and location_filter != "All":
        query += " AND camera_location = %s"
        params.append(location_filter)

    query += " ORDER BY recognized_at DESC LIMIT %s"
    params.append(limit)

    cursor.execute(query, params)
    rows = rows_to_dicts(cursor.fetchall(), cursor)
    conn.close()
    return rows


def get_person_movement(company_id, person_id, date_filter=None):
    conn = get_connection()
    cursor = conn.cursor()
    query = """
        SELECT recognized_at, camera_name, camera_location,
               confidence, status, snapshot_path
        FROM recognition_logs
        WHERE company_id=%s AND person_id=%s AND status='Known'
    """
    params = [company_id, person_id]
    if date_filter:
        query += " AND DATE(recognized_at) = %s"
        params.append(date_filter)
    query += " ORDER BY recognized_at ASC"
    cursor.execute(query, params)
    rows = rows_to_dicts(cursor.fetchall(), cursor)
    conn.close()
    return rows


def get_log_summary(company_id):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM recognition_logs WHERE company_id=%s", (company_id,))
    total = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM recognition_logs WHERE company_id=%s AND status='Known'", (company_id,))
    known = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM recognition_logs WHERE company_id=%s AND status='Unknown'", (company_id,))
    unknown = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM persons WHERE company_id=%s AND is_active=TRUE", (company_id,))
    persons = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM cameras WHERE company_id=%s AND is_active=TRUE", (company_id,))
    cameras = cursor.fetchone()[0]

    conn.close()
    return {"total_logs": total, "known": known, "unknown": unknown,
            "registered_persons": persons, "active_cameras": cameras}


def get_distinct_filter_values(company_id):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT DISTINCT person_name FROM recognition_logs
        WHERE company_id=%s AND person_name != 'Unknown Person'
        ORDER BY person_name
    """, (company_id,))
    persons = [r[0] for r in cursor.fetchall()]

    cursor.execute("""
        SELECT DISTINCT camera_name FROM recognition_logs
        WHERE company_id=%s ORDER BY camera_name
    """, (company_id,))
    cameras = [r[0] for r in cursor.fetchall()]

    cursor.execute("""
        SELECT DISTINCT camera_location FROM recognition_logs
        WHERE company_id=%s ORDER BY camera_location
    """, (company_id,))
    locations = [r[0] for r in cursor.fetchall()]

    conn.close()
    return persons, cameras, locations


# ═══════════════════════════════════════════════════════════════════════════════
# PENDING APPROVALS
# ═══════════════════════════════════════════════════════════════════════════════

def add_pending_approval(company_id, snapshot_path, face_encoding,
                         camera_name="", camera_location=""):
    conn = get_connection()
    cursor = conn.cursor()
    encoding_json = json.dumps(
        face_encoding.tolist() if hasattr(face_encoding, 'tolist') else list(face_encoding)
    )
    cursor.execute("""
        INSERT INTO pending_approvals
            (company_id, snapshot_path, face_encoding, camera_name, camera_location)
        VALUES (%s, %s, %s, %s, %s)
    """, (company_id, snapshot_path, encoding_json, camera_name, camera_location))
    conn.commit()
    conn.close()


def get_pending_approvals(company_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT * FROM pending_approvals
        WHERE company_id=%s AND status='pending'
        ORDER BY detected_at DESC
    """, (company_id,))
    rows = rows_to_dicts(cursor.fetchall(), cursor)
    conn.close()
    return rows


def get_pending_count(company_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT COUNT(*) FROM pending_approvals
        WHERE company_id=%s AND status='pending'
    """, (company_id,))
    count = cursor.fetchone()[0]
    conn.close()
    return count


def approve_pending(pending_id, company_id, person_id, name, department):
    import numpy as np
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM pending_approvals WHERE id=%s", (pending_id,))
    row = dict_from_row(cursor.fetchone(), cursor)
    conn.close()
    if not row:
        return False, "Record not found."
    encoding = np.array(json.loads(row["face_encoding"]))
    success, message = register_person(
        person_id=person_id, company_id=company_id,
        name=name, department=department,
        image_path=row["snapshot_path"], face_encoding=encoding
    )
    if success:
        conn2 = get_connection()
        cursor2 = conn2.cursor()
        cursor2.execute("UPDATE pending_approvals SET status='approved' WHERE id=%s", (pending_id,))
        conn2.commit()
        conn2.close()
    return success, message


def reject_pending(pending_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("UPDATE pending_approvals SET status='rejected' WHERE id=%s", (pending_id,))
    conn.commit()
    conn.close()