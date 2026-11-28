"""
app.py - Admin Dashboard
Run with: streamlit run app.py
"""

# TensorFlow MUST be imported before pandas/pyarrow on Windows: pyarrow ships its
# own msvcp140.dll, and if that loads first TensorFlow fails with
# "DLL load failed while importing _pywrap_tensorflow_internal".
import os as _os
_os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")  # DeepFace/ArcFace needs tf-keras, not Keras 3
import tensorflow  # noqa: F401,E402  (import order matters, keep first)

import streamlit as st
import cv2
import pandas as pd
import os
import time
import io
from datetime import datetime

from config import APP_TITLE, APP_ICON, ADMIN_USERNAME, ADMIN_PASSWORD, FACE_IMAGES_DIR
from database import (
    initialize_database, seed_admin,
    get_all_companies, get_company, create_company, update_company, delete_company,
    create_company_admin,
    get_company_cameras, add_camera, update_camera, delete_camera,
    get_company_persons, register_person, update_person, soft_delete_person,
    add_face_angle, get_face_angles,
    get_company_logs, get_log_summary, get_distinct_filter_values,
    get_person_movement,
    get_pending_approvals, get_pending_count,
    approve_pending, reject_pending,
    verify_admin,
)
from face_utils import (
    get_face_encoding_from_image, get_face_encoding_from_frame,
    save_face_image
)
from face_utils import save_snapshot
from camera import CameraManager

# ─── Setup ────────────────────────────────────────────────────────────────────
st.set_page_config(page_title=APP_TITLE, page_icon=APP_ICON,
                   layout="wide", initial_sidebar_state="expanded")

initialize_database()
if ADMIN_PASSWORD:
    seed_admin(ADMIN_USERNAME, ADMIN_PASSWORD, is_super=True)


def init_session():
    defaults = {
        "logged_in":  False,
        "is_super":   False,
        "company_id": None,
        "username":   None,
        "manager":    None,
        "page":       "Dashboard",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_session()


def get_manager() -> CameraManager:
    if st.session_state.manager is None:
        st.session_state.manager = CameraManager()
    return st.session_state.manager


# ═══════════════════════════════════════════════════════════════════════════════
# LOGIN
# ═══════════════════════════════════════════════════════════════════════════════

def login_page():
    _, col, _ = st.columns([1, 2, 1])
    with col:
        st.markdown(f"# {APP_ICON} {APP_TITLE}")
        st.markdown("### Admin Login")
        with st.form("login"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            if st.form_submit_button("🔓 Login", use_container_width=True):
                valid, is_super, company_id = verify_admin(username, password)
                if valid:
                    st.session_state.logged_in  = True
                    st.session_state.is_super   = is_super
                    st.session_state.company_id = company_id
                    st.session_state.username   = username
                    st.rerun()
                else:
                    st.error("❌ Invalid credentials.")


# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════

def render_sidebar():
    manager    = get_manager()
    company_id = st.session_state.company_id
    is_super   = st.session_state.is_super

    with st.sidebar:
        st.markdown(f"## {APP_ICON} {APP_TITLE}")
        st.caption(f"👤 {st.session_state.username}")
        if is_super:
            st.caption("🔑 Super Admin")
        elif company_id:
            company = get_company(company_id)
            st.caption(f"🏢 {company['name'] if company else company_id}")
        st.markdown("---")

        pending = get_pending_count(company_id) if company_id else 0
        running = manager.running_count(company_id)

        pages = {}
        if is_super:
            pages["🏢 Companies"] = "Companies"
        pages["📊 Dashboard"]         = "Dashboard"
        pages["🎥 Camera Management"] = "Cameras"
        pages["📷 Live Monitor"]      = "Live"
        pages["👤 Register Person"]   = "Register"
        pages["👥 Manage Persons"]    = "Manage"
        pages["📋 Activity Logs"]     = "Logs"
        pages["🗺️ Movement Timeline"] = "Movement"
        pages[f"🔔 Pending{f' ({pending})' if pending > 0 else ''}"] = "Pending"
        pages["⚙️ Settings"]          = "Settings"

        for label, page in pages.items():
            btn_type = "primary" if st.session_state.page == page else "secondary"
            if st.button(label, use_container_width=True, type=btn_type):
                st.session_state.page = page
                st.rerun()

        st.markdown("---")
        status = f"🟢 {running} Camera(s) Running" if running > 0 else "🔴 No Cameras Running"
        st.info(status)

        if st.button("🚪 Logout", use_container_width=True):
            manager.stop_all()
            for k in list(st.session_state.keys()):
                del st.session_state[k]
            st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# HELPER
# ═══════════════════════════════════════════════════════════════════════════════

def get_company_id():
    """Get current company_id — for super admin, show company selector."""
    if st.session_state.is_super:
        companies = get_all_companies()
        if not companies:
            st.warning("No companies yet. Create one first.")
            return None
        options = {c["name"]: c["company_id"] for c in companies}
        selected = st.selectbox("Select Company", list(options.keys()))
        return options[selected]
    return st.session_state.company_id


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: COMPANIES (Super Admin Only)
# ═══════════════════════════════════════════════════════════════════════════════

def page_companies():
    st.title("🏢 Company Management")

    # Add company
    st.subheader("➕ Create New Company")
    with st.form("add_company"):
        col1, col2 = st.columns(2)
        with col1:
            cid  = st.text_input("Company ID *", placeholder="e.g. COMP001")
            name = st.text_input("Company Name *", placeholder="e.g. Swift Factory")
            desc = st.text_area("Description", placeholder="What does this company do?")
        with col2:
            addr    = st.text_input("Address")
            contact = st.text_input("Contact")
            st.markdown("**Create Company Admin**")
            adm_user = st.text_input("Admin Username")
            adm_pass = st.text_input("Admin Password", type="password")

        if st.form_submit_button("✅ Create Company", use_container_width=True, type="primary"):
            if not cid or not name:
                st.error("Company ID and Name are required.")
            else:
                success, msg = create_company(cid.strip(), name.strip(), desc, addr, contact)
                if success:
                    st.success(msg)
                    if adm_user and adm_pass:
                        ok, amsg = create_company_admin(adm_user, adm_pass, cid.strip())
                        if ok:
                            st.success(amsg)
                        else:
                            st.error(amsg)
                    st.rerun()
                else:
                    st.error(msg)

    st.markdown("---")
    st.subheader("📋 All Companies")
    companies = get_all_companies()

    if not companies:
        st.info("No companies created yet.")
        return

    for company in companies:
        with st.expander(f"🏢 {company['name']}  |  ID: {company['company_id']}"):
            col1, col2, col3 = st.columns([2, 2, 1])
            with col1:
                st.markdown(f"**ID:** `{company['company_id']}`")
                st.markdown(f"**Name:** {company['name']}")
                st.markdown(f"**Description:** {company['description']}")
            with col2:
                st.markdown(f"**Address:** {company['address']}")
                st.markdown(f"**Contact:** {company['contact']}")
                st.markdown(f"**Created:** {company['created_at']}")
            with col3:
                if st.button("🗑️ Delete", key=f"del_company_{company['company_id']}"):
                    delete_company(company["company_id"])
                    st.rerun()

            with st.form(f"edit_company_{company['company_id']}"):
                new_name = st.text_input("Name", value=company["name"])
                new_desc = st.text_area("Description", value=company["description"])
                new_addr = st.text_input("Address", value=company["address"])
                new_cont = st.text_input("Contact", value=company["contact"])
                if st.form_submit_button("💾 Update"):
                    update_company(company["company_id"], new_name, new_desc, new_addr, new_cont)
                    st.success("Updated!")
                    st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════

def page_dashboard():
    st.title("📊 Dashboard")
    company_id = get_company_id()
    if not company_id:
        return

    summary = get_log_summary(company_id)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("👥 Persons",    summary["registered_persons"])
    c2.metric("🎥 Cameras",    summary["active_cameras"])
    c3.metric("📋 Total Logs", summary["total_logs"])
    c4.metric("✅ Known",      summary["known"])
    c5.metric("⚠️ Unknown",    summary["unknown"])

    st.markdown("---")
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("🕐 Recent Activity")
        logs = get_company_logs(company_id, limit=10)
        if logs:
            df = pd.DataFrame(logs)
            cols = ["person_name", "camera_name", "camera_location",
                    "status", "confidence", "recognized_at"]
            df = df[cols]
            df.columns = ["Person", "Camera", "Location", "Status", "Conf%", "Time"]
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info("No activity yet. Start cameras to begin.")

    with col2:
        st.subheader("🎥 Cameras")
        cameras = get_company_cameras(company_id)
        manager = get_manager()
        for cam in cameras:
            inst = manager.get_camera(company_id, cam["camera_id"])
            status = "🟢" if inst and inst.is_running() else "🔴"
            st.markdown(f"{status} **{cam['name']}**  \n📍 {cam['location']}")
            st.markdown("---")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: CAMERA MANAGEMENT
# ═══════════════════════════════════════════════════════════════════════════════

def page_cameras():
    st.title("🎥 Camera Management")
    company_id = get_company_id()
    if not company_id:
        return

    manager = get_manager()

    st.subheader("➕ Add Camera")
    with st.form("add_cam"):
        col1, col2 = st.columns(2)
        with col1:
            cam_id   = st.text_input("Camera ID *", placeholder="CAM001")
            cam_name = st.text_input("Camera Name *", placeholder="Factory Entrance")
            cam_loc  = st.text_input("Location *", placeholder="Main Gate")
        with col2:
            cam_url  = st.text_input("RTSP URL or Index *",
                                     placeholder="rtsp://admin:pass@192.168.1.100:554/stream or 0")
            cam_type = st.selectbox("Camera Type",
                                    ["IP Camera", "CCTV", "Webcam", "USB Camera", "PTZ Camera"])
            cam_desc = st.text_input("Description", placeholder="Optional description")

        if st.form_submit_button("➕ Add Camera", use_container_width=True, type="primary"):
            if not cam_id or not cam_name or not cam_loc or not cam_url:
                st.error("All required fields must be filled.")
            elif not (cam_url.strip().isdigit() or "://" in cam_url):
                st.error("Invalid camera source. Use a webcam index like 0 (laptop camera) "
                         "or 1 (USB camera), or a stream URL like rtsp://...")
            else:
                success, msg = add_camera(
                    cam_id.strip(), company_id, cam_name.strip(),
                    cam_loc.strip(), cam_url.strip(), cam_desc, cam_type
                )
                if success:
                    st.success(msg)
                else:
                    st.error(msg)
                if success:
                    st.rerun()

    st.markdown("---")
    st.subheader("📋 Configured Cameras")
    cameras = get_company_cameras(company_id)

    if not cameras:
        st.info("No cameras added yet.")
        return

    # Start All / Stop All
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("▶️ Start All", use_container_width=True, type="primary"):
            for cam in cameras:
                src = int(cam["rtsp_url"]) if cam["rtsp_url"].isdigit() else cam["rtsp_url"]
                manager.start_camera(company_id, cam["camera_id"],
                                     src, cam["name"], cam["location"])
            st.success(f"Started {len(cameras)} camera(s)!")
            st.rerun()
    with col2:
        if st.button("⏹️ Stop All", use_container_width=True):
            manager.stop_all_company(company_id)
            st.rerun()
    with col3:
        if st.button("🔄 Reload Faces", use_container_width=True):
            manager.reload_faces_company(company_id)
            st.success("Face data reloaded!")

    st.markdown("---")

    for cam in cameras:
        inst       = manager.get_camera(company_id, cam["camera_id"])
        is_running = inst and inst.is_running()
        status     = "🟢 Running" if is_running else "🔴 Stopped"

        with st.expander(f"📷 {cam['name']}  |  📍 {cam['location']}  |  {status}"):
            if inst and not is_running and inst.last_error:
                st.error(f"Camera failed to start: {inst.last_error}. "
                         "For a laptop webcam the URL should be 0. "
                         "Delete this camera and add it again with the correct source.")
            col1, col2, col3 = st.columns([2, 2, 1])
            with col1:
                st.markdown(f"**ID:** `{cam['camera_id']}`")
                st.markdown(f"**Type:** {cam['camera_type']}")
                st.markdown(f"**URL:** `{cam['rtsp_url']}`")
                st.markdown(f"**Description:** {cam['description']}")
            with col2:
                if is_running and inst:
                    st.metric("FPS", inst.fps)
                    results = inst.get_current_results()
                    for r in results:
                        if r["status"] == "Known":
                            st.success(f"✅ {r['name']} — {r['confidence']}%")
                        else:
                            st.error("❓ Unknown")
            with col3:
                if not is_running:
                    if st.button("▶️ Start", key=f"s_{cam['camera_id']}",
                                 use_container_width=True, type="primary"):
                        src = int(cam["rtsp_url"]) if cam["rtsp_url"].isdigit() else cam["rtsp_url"]
                        manager.start_camera(company_id, cam["camera_id"],
                                             src, cam["name"], cam["location"])
                        st.rerun()
                else:
                    if st.button("⏹️ Stop", key=f"st_{cam['camera_id']}",
                                 use_container_width=True):
                        manager.stop_camera(company_id, cam["camera_id"])
                        st.rerun()

                if st.button("🗑️ Delete", key=f"d_{cam['camera_id']}",
                             use_container_width=True):
                    manager.stop_camera(company_id, cam["camera_id"])
                    delete_camera(cam["camera_id"], company_id)
                    st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: LIVE MONITOR
# ═══════════════════════════════════════════════════════════════════════════════

def page_live():
    st.title("📷 Live Camera Monitor")
    company_id = st.session_state.company_id or (
        get_all_companies()[0]["company_id"] if get_all_companies() else None
    )
    if not company_id:
        return

    manager  = get_manager()
    cam_dict = manager.get_company_cameras(company_id)

    if not cam_dict:
        st.info("No cameras running. Go to Camera Management to start cameras.")
        return

    running_cams = [(k, v) for k, v in cam_dict.items() if v.is_running()]
    if not running_cams:
        st.info("No cameras running.")
        return

    st.write(f"**{len(running_cams)} camera(s) live**")

    placeholders = {}
    for i in range(0, len(running_cams), 2):
        cols = st.columns(2)
        for j, (key, cam) in enumerate(running_cams[i:i+2]):
            with cols[j]:
                st.markdown(f"**{cam.camera_name}** — 📍 {cam.camera_location}")
                placeholders[key] = {
                    "status": st.empty(),
                    "frame":  st.empty()
                }

    while True:
        for key, cam in running_cams:
            if not cam.is_running():
                continue
            frame = cam.get_current_frame()
            if frame is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                placeholders[key]["frame"].image(
                    rgb, channels="RGB",
                    use_column_width=True,
                    caption=f"FPS: {cam.fps}"
                )
            results = cam.get_current_results()
            if results:
                names = ["✅ " + r["name"] if r["status"] == "Known"
                         else "❓ Unknown" for r in results]
                placeholders[key]["status"].success(" | ".join(names))
            else:
                placeholders[key]["status"].info("Monitoring...")
        time.sleep(0.05)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: REGISTER PERSON
# ═══════════════════════════════════════════════════════════════════════════════

def page_register():
    st.title("👤 Register Person")
    company_id = get_company_id()
    if not company_id:
        return

    tab1, tab2 = st.tabs(["📁 Upload Photo", "📷 Live Capture"])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            pid  = st.text_input("Person ID *", placeholder="EMP001")
            name = st.text_input("Full Name *", placeholder="Ahmed Ali")
            dept = st.text_input("Department", placeholder="Engineering")
            img  = st.file_uploader("Face Photo *", type=["jpg", "jpeg", "png"])
        with col2:
            if img:
                st.image(img, width=250)

        if st.button("✅ Register", type="primary", disabled=not img):
            if not pid or not name:
                st.error("Person ID and Name required.")
            else:
                with st.spinner("Processing..."):
                    import tempfile
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
                        tmp.write(img.getbuffer())
                        tmp_path = tmp.name
                    encoding, msg = get_face_encoding_from_image(tmp_path)
                    if encoding is None:
                        st.error(f"❌ {msg}")
                        os.unlink(tmp_path)
                    else:
                        image_path = save_face_image(tmp_path, pid.strip(), is_file=True)
                        os.unlink(tmp_path)
                        success, message = register_person(
                            pid.strip(), company_id, name.strip(),
                            dept.strip(), image_path, encoding
                        )
                        if success:
                            st.success(message)
                            get_manager().reload_faces_company(company_id)
                        else:
                            st.error(message)

    with tab2:
        manager = get_manager()
        cams    = {k: v for k, v in manager.get_company_cameras(company_id).items()
                   if v.is_running()}
        if not cams:
            st.warning("Start a camera first from Camera Management.")
        else:
            selected_key = st.selectbox("Camera", list(cams.keys()),
                                        format_func=lambda k: cams[k].camera_name)
            col1, _ = st.columns(2)
            with col1:
                cap_pid  = st.text_input("Person ID *", key="cap_pid")
                cap_name = st.text_input("Full Name *", key="cap_name")
                cap_dept = st.text_input("Department", key="cap_dept")

            if st.button("📸 Capture & Register", type="primary"):
                if not cap_pid or not cap_name:
                    st.error("Person ID and Name required.")
                else:
                    cam   = cams[selected_key]
                    frame = cam.get_current_frame()
                    if frame is None:
                        st.error("No frame available.")
                    else:
                        encoding, msg = get_face_encoding_from_frame(frame)
                        if encoding is None:
                            st.error(f"❌ {msg}")
                        else:
                            image_path = save_face_image(frame, cap_pid.strip(), is_file=False)
                            success, message = register_person(
                                cap_pid.strip(), company_id, cap_name.strip(),
                                cap_dept.strip(), image_path, encoding
                            )
                            if success:
                                st.success(message)
                                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                                st.image(rgb, width=250)
                                get_manager().reload_faces_company(company_id)
                            else:
                                st.error(message)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: MANAGE PERSONS
# ═══════════════════════════════════════════════════════════════════════════════

def page_manage():
    st.title("👥 Manage Persons")
    company_id = get_company_id()
    if not company_id:
        return

    persons = get_company_persons(company_id)
    if not persons:
        st.info("No persons registered yet.")
        return

    st.write(f"**{len(persons)} person(s)**")

    for p in persons:
        with st.expander(f"👤 {p['name']}  |  {p['person_id']}  |  {p['department']}"):
            col1, col2, col3 = st.columns([2, 2, 1])
            with col1:
                if p["image_path"] and os.path.exists(p["image_path"]):
                    st.image(p["image_path"], width=150)
                else:
                    st.caption("No image")
            with col2:
                st.markdown(f"**Name:** {p['name']}")
                st.markdown(f"**ID:** `{p['person_id']}`")
                st.markdown(f"**Department:** {p['department']}")
                st.markdown(f"**Registered:** {p['registered_at']}")
            with col3:
                if st.button("🗑️ Delete", key=f"del_{p['person_id']}"):
                    soft_delete_person(p["person_id"], company_id)
                    get_manager().reload_faces_company(company_id)
                    st.rerun()

            st.markdown("---")
            angles = get_face_angles(p["person_id"], company_id)
            st.markdown(f"**📐 Angles:** {len(angles)} — " +
                        ", ".join([a["angle_label"] for a in angles]))

            with st.form(key=f"angle_{p['person_id']}"):
                angle_label = st.selectbox(
                    "Add Angle",
                    ["left", "right", "up", "down", "with glasses", "different lighting"],
                    key=f"asel_{p['person_id']}"
                )
                angle_photo = st.file_uploader("Photo", type=["jpg","jpeg","png"],
                                               key=f"aup_{p['person_id']}")
                if st.form_submit_button("➕ Add Angle", use_container_width=True):
                    if not angle_photo:
                        st.error("Upload photo first.")
                    else:
                        import tempfile
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
                            tmp.write(angle_photo.getbuffer())
                            tmp_path = tmp.name
                        with st.spinner("Processing..."):
                            encoding, msg = get_face_encoding_from_image(tmp_path)
                        if encoding is None:
                            os.unlink(tmp_path)
                            st.error(f"❌ {msg}")
                        else:
                            img_path = save_face_image(
                                tmp_path, f"{p['person_id']}_{angle_label}", is_file=True
                            )
                            os.unlink(tmp_path)
                            success, message = add_face_angle(
                                p["person_id"], company_id, encoding, angle_label, img_path
                            )
                            if success:
                                st.success(message)
                                get_manager().reload_faces_company(company_id)
                                st.rerun()
                            else:
                                st.error(message)

            with st.form(f"edit_{p['person_id']}"):
                new_name = st.text_input("Name", value=p["name"])
                new_dept = st.text_input("Department", value=p["department"])
                if st.form_submit_button("💾 Save Changes"):
                    update_person(p["person_id"], company_id, new_name, new_dept)
                    st.success("Updated!")
                    st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: ACTIVITY LOGS
# ═══════════════════════════════════════════════════════════════════════════════

def page_logs():
    st.title("📋 Activity Logs")
    company_id = get_company_id()
    if not company_id:
        return

    persons, cameras, locations = get_distinct_filter_values(company_id)

    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        date_f   = st.date_input("Date", value=None)
    with col2:
        status_f = st.selectbox("Status", ["All", "Known", "Unknown"])
    with col3:
        person_f = st.selectbox("Person", ["All"] + persons)
    with col4:
        camera_f = st.selectbox("Camera", ["All"] + cameras)
    with col5:
        loc_f    = st.selectbox("Location", ["All"] + locations)

    logs = get_company_logs(
        company_id,
        date_filter=date_f.strftime("%Y-%m-%d") if date_f else None,
        status_filter=status_f,
        person_filter=person_f,
        camera_filter=camera_f,
        location_filter=loc_f,
    )

    st.write(f"**{len(logs)} log(s) found**")

    if not logs:
        st.info("No logs found.")
        return

    df = pd.DataFrame(logs)
    display = df[["person_name", "person_id", "department",
                  "camera_name", "camera_location",
                  "status", "confidence", "recognized_at"]]
    display.columns = ["Name", "ID", "Dept", "Camera", "Location",
                       "Status", "Conf%", "Time"]

    def color_status(val):
        return f"color: {'green' if val == 'Known' else 'red'}; font-weight: bold"

    st.dataframe(
        display.style.applymap(color_status, subset=["Status"]),
        use_container_width=True, hide_index=True
    )

    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            "⬇️ Download CSV",
            data=display.to_csv(index=False).encode(),
            file_name=f"logs_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv", use_container_width=True
        )
    with col2:
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as w:
            display.to_excel(w, index=False)
        st.download_button(
            "⬇️ Download Excel",
            data=buf.getvalue(),
            file_name=f"logs_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True
        )


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: MOVEMENT TIMELINE
# ═══════════════════════════════════════════════════════════════════════════════

def page_movement():
    st.title("🗺️ Movement Timeline")
    st.markdown("Track where and when a person moved across all cameras.")
    company_id = get_company_id()
    if not company_id:
        return

    persons = get_company_persons(company_id)
    if not persons:
        st.info("No persons registered.")
        return

    col1, col2 = st.columns(2)
    with col1:
        options  = {f"{p['name']} ({p['person_id']})": p["person_id"] for p in persons}
        selected = st.selectbox("Select Person", list(options.keys()))
        pid      = options[selected]
    with col2:
        date_f = st.date_input("Date (optional)", value=None)

    movements = get_person_movement(
        company_id, pid,
        date_filter=date_f.strftime("%Y-%m-%d") if date_f else None
    )

    if not movements:
        st.info("No movement data found for this person.")
        return

    st.markdown(f"**{len(movements)} detection(s) found**")
    st.markdown("---")

    # Timeline
    for i, move in enumerate(movements):
        col1, col2, col3 = st.columns([1, 2, 1])
        with col1:
            st.markdown(f"**🕐 {move['recognized_at']}**")
        with col2:
            st.markdown(f"📍 **{move['camera_location']}**")
            st.markdown(f"📷 {move['camera_name']}  |  🎯 {move['confidence']}%")
        with col3:
            if i < len(movements) - 1:
                nxt = movements[i + 1]
                st.markdown(f"⬇️ → **{nxt['camera_location']}**")
            else:
                st.markdown("🏁 Last seen")
        st.markdown("---")

    # Summary path
    path = " → ".join([m["camera_location"] for m in movements])
    st.info(f"**Movement Path:** {path}")

    # Table
    df = pd.DataFrame(movements)
    df = df[["recognized_at", "camera_name", "camera_location", "confidence"]]
    df.columns = ["Time", "Camera", "Location", "Confidence %"]
    st.dataframe(df, use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: PENDING APPROVALS
# ═══════════════════════════════════════════════════════════════════════════════

def page_pending():
    st.title("🔔 Pending Approvals")
    company_id = get_company_id()
    if not company_id:
        return

    pending = get_pending_approvals(company_id)
    if not pending:
        st.success("✅ No pending approvals.")
        return

    st.write(f"**{len(pending)} unknown face(s) to review**")

    for record in pending:
        col1, col2 = st.columns([1, 2])
        with col1:
            if record["snapshot_path"] and os.path.exists(record["snapshot_path"]):
                st.image(record["snapshot_path"], width=200)
            st.caption(f"📷 {record['camera_name']}")
            st.caption(f"📍 {record['camera_location']}")
            st.caption(f"🕐 {record['detected_at']}")

        with col2:
            with st.form(f"approve_{record['id']}"):
                pid  = st.text_input("Person ID *")
                name = st.text_input("Full Name *")
                dept = st.text_input("Department")
                c1, c2 = st.columns(2)
                with c1:
                    approve = st.form_submit_button("✅ Approve", use_container_width=True,
                                                    type="primary")
                with c2:
                    reject  = st.form_submit_button("❌ Reject", use_container_width=True)

                if approve:
                    if not pid or not name:
                        st.error("Person ID and Name required.")
                    else:
                        ok, msg = approve_pending(record["id"], company_id,
                                                  pid.strip(), name.strip(), dept.strip())
                        if ok:
                            st.success(f"✅ {name} registered!")
                            get_manager().reload_faces_company(company_id)
                            time.sleep(0.5)
                            st.rerun()
                        else:
                            st.error(msg)
                if reject:
                    reject_pending(record["id"])
                    st.rerun()
        st.markdown("---")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: SETTINGS
# ═══════════════════════════════════════════════════════════════════════════════

def page_settings():
    st.title("⚙️ Settings")
    st.info("Edit **config.py** to change settings permanently.")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("System Info")
        company_id = st.session_state.company_id
        if company_id:
            summary = get_log_summary(company_id)
            st.json(summary)

    with col2:
        st.subheader("API Info")
        st.markdown("""
        **Run API server:**
        ```bash
        uvicorn api:app --host 0.0.0.0 --port 8000
        ```
        **API Docs:** `http://localhost:8000/docs`

        **Key Endpoints:**
        - `POST /api/auth/token` — Get token
        - `GET /api/companies/{id}/logs` — Get logs
        - `GET /api/persons/{company_id}/{person_id}/movement` — Movement
        """)


# ═══════════════════════════════════════════════════════════════════════════════
# ROUTER
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    if not st.session_state.logged_in:
        login_page()
        return

    render_sidebar()
    page = st.session_state.page

    if page == "Companies":
        page_companies()
    elif page == "Dashboard":
        page_dashboard()
    elif page == "Cameras":
        page_cameras()
    elif page == "Live":
        page_live()
    elif page == "Register":
        page_register()
    elif page == "Manage":
        page_manage()
    elif page == "Logs":
        page_logs()
    elif page == "Movement":
        page_movement()
    elif page == "Pending":
        page_pending()
    elif page == "Settings":
        page_settings()


if __name__ == "__main__":
    main()
