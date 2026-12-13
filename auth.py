import re
import sqlite3

import bcrypt
import streamlit as st

import database

EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def hash_password(password):
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password, password_hash):
    return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))


def password_errors(password):
    if len(password) < 8:
        return "Password must contain at least 8 characters."
    if len(password.encode("utf-8")) > 72:
        return "Password must be no more than 72 bytes."
    if not re.search(r"[A-Z]", password):
        return "Password must contain at least one uppercase letter."
    if not re.search(r"[a-z]", password):
        return "Password must contain at least one lowercase letter."
    if not re.search(r"\d", password):
        return "Password must contain at least one number."
    return None


def initialize_auth_state():
    st.session_state.setdefault("auth_mode", "welcome")
    st.session_state.setdefault("auth_page", None)
    st.session_state.setdefault("session_token", None)
    st.session_state.setdefault("auth_user", None)
    st.session_state.setdefault("guest_assessments", [])
    st.session_state.setdefault("auth_notice", None)
    database.initialize_database()

    if st.session_state.auth_user is None and st.session_state.session_token:
        st.session_state.auth_user = database.get_authenticated_user(st.session_state.session_token)
    if st.session_state.auth_user:
        st.session_state.auth_mode = "account"
    elif st.session_state.auth_mode not in ("welcome", "guest", "login", "register"):
        st.session_state.auth_mode = "welcome"


def enter_guest():
    st.session_state.auth_mode = "guest"
    st.session_state.auth_page = None
    st.session_state.auth_user = None
    st.session_state.session_token = None
    clear_assessment_state()
    st.session_state.main_navigation = "Home dashboard"


def clear_assessment_state():
    for key in (
        "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
        "exang", "oldpeak", "slope", "ca", "thal",
    ):
        st.session_state.pop(key, None)
    st.session_state.history = []
    st.session_state.assessment_result = None
    st.session_state.assessment_error = None
    st.session_state.guest_assessments = []


def logout():
    database.delete_session(st.session_state.session_token)
    st.session_state.session_token = None
    st.session_state.auth_user = None
    clear_assessment_state()
    st.session_state.auth_mode = "welcome"
    st.session_state.auth_page = None
    st.session_state.main_navigation = "Home dashboard"


def welcome_page():
    with st.container(border=True, key="auth-welcome-card"):
        left, right = st.columns([1.15, 0.85], vertical_alignment="center")
        with left:
            with st.container(key="auth-welcome-brand"):
                st.markdown("## :material/ecg_heart: HeartSense")
                st.divider()
            st.badge(
                "HEART HEALTH · EDUCATIONAL TOOL",
                icon=":material/health_and_safety:",
                color="blue",
            )
            st.title("Your Heart Health Journey Starts Here")
            st.write(
                "Explore heart-health information and an educational prediction model. "
                "Create an account to keep your assessment history, or explore privately "
                "as a guest."
            )
            with st.container(key="auth-welcome-note"):
                st.caption(
                    "HeartSense is for education only and is not a diagnosis or a substitute "
                    "for professional medical advice."
                )
            guest_column, patient_column = st.columns(2, gap="small")
            with guest_column:
                with st.container(border=True, key="auth-welcome-guest"):
                    st.button(
                        "Continue as Guest",
                        type="primary",
                        icon=":material/person:",
                        icon_position="left",
                        on_click=enter_guest,
                        width="stretch",
                        wrap=False,
                        key="welcome-guest-entry",
                    )
                    with st.container(key="auth-welcome-guest-copy"):
                        st.caption("Explore without saving assessment history.")
            with patient_column:
                with st.container(border=True, key="auth-welcome-patient"):
                    st.button(
                        "Patient Login / Register",
                        icon=":material/login:",
                        icon_position="left",
                        on_click=set_auth_page,
                        args=("login",),
                        width="stretch",
                        wrap=False,
                        key="welcome-patient-entry",
                    )
                    with st.container(key="auth-welcome-patient-copy"):
                        st.caption("Save and review your assessments.")
        with right:
            with st.container(border=True, key="auth-welcome-art"):
                st.image(
                    "assets/heartsense-welcome.svg",
                    alt="Teal heart with a navy ECG pulse line",
                    width="stretch",
                )
                st.markdown(
                    "### Heart health, made clearer",
                    text_alignment="center",
                )
                st.caption(
                    "Educational insights and transparent model information.",
                    text_alignment="center",
                )
        with st.container(key="auth-welcome-info-strip"):
            educational, insight, powered = st.columns(3)
            with educational:
                with st.container(key="auth-welcome-info-educational"):
                    st.markdown(
                        ":material/info: **For educational use only**",
                        text_alignment="center",
                    )
                    st.caption(
                        "Not a diagnosis or substitute for professional medical advice.",
                        text_alignment="center",
                    )
            with insight:
                with st.container(key="auth-welcome-info-insight"):
                    st.markdown(
                        ":material/favorite: **Better Insights. Healthier Tomorrow.**",
                        text_alignment="center",
                    )
            with powered:
                with st.container(key="auth-welcome-info-powered"):
                    st.markdown(
                        ":material/model_training: **Powered by Machine Learning.**",
                        text_alignment="center",
                    )


def login_form():
    with st.container(border=True, key="auth-login-card"):
        st.title("Welcome back")
        st.caption("Log in to access your personal HeartSense account.")
        if st.session_state.auth_notice:
            st.success(st.session_state.pop("auth_notice"))
    show_password = st.checkbox("Show password", key="login_show_password")
    with st.container(border=True, key="auth-login-form-card"):
        with st.form("login_form"):
            email = st.text_input("Email address", key="login_email")
            password = st.text_input(
                "Password",
                type="default" if show_password else "password",
                key="login_password",
            )
            submitted = st.form_submit_button("Login", type="primary", width="stretch")
    if submitted:
        email = email.strip()
        if not EMAIL_PATTERN.match(email):
            st.error("Enter a valid email address.")
            return
        if not password:
            st.error("Enter your password.")
            return
        user = database.get_user_by_email(email)
        if not user or not verify_password(password, user["password_hash"]):
            st.error("Email or password is incorrect.")
            return
        token = database.create_session(user["user_id"])
        st.session_state.session_token = token
        st.session_state.auth_user = database.get_authenticated_user(token)
        clear_assessment_state()
        st.session_state.auth_mode = "account"
        st.session_state.auth_page = None
        st.session_state.main_navigation = "My dashboard"
        st.rerun()
    st.button(
        "Register now",
        icon=":material/person_add:",
        on_click=lambda: set_auth_page("register"),
        width="stretch",
    )
    st.button("Continue as Guest", icon=":material/person:", on_click=enter_guest, width="stretch")


def set_auth_page(page):
    st.session_state.auth_mode = page
    st.session_state.auth_page = page


def register_form():
    with st.container(border=True, key="auth-register-card"):
        st.title("Create your HeartSense account")
        st.caption("Your account lets you keep assessments you choose to save.")
    show_password = st.checkbox("Show passwords", key="register_show_password")
    password_type = "default" if show_password else "password"
    with st.container(border=True, key="auth-register-form-card"):
        with st.form("register_form"):
            full_name = st.text_input("Full name", key="register_full_name")
            email = st.text_input("Email address", key="register_email")
            age = st.number_input(
                "Age (optional)",
                min_value=1,
                max_value=120,
                value=None,
                key="register_age",
            )
            password = st.text_input("Password", type=password_type, key="register_password")
            confirm_password = st.text_input(
                "Confirm password",
                type=password_type,
                key="register_confirm_password",
            )
            submitted = st.form_submit_button(
                "Create account",
                type="primary",
                width="stretch",
            )
    if submitted:
        full_name = full_name.strip()
        email = email.strip()
        if len(full_name) < 2:
            st.error("Enter your full name.")
            return
        if not EMAIL_PATTERN.match(email):
            st.error("Enter a valid email address.")
            return
        if age is not None and (not isinstance(age, int) or not 1 <= age <= 120):
            st.error("Enter an age from 1 to 120, or leave it blank.")
            return
        error = password_errors(password)
        if error:
            st.error(error)
            return
        if password != confirm_password:
            st.error("Passwords do not match.")
            return
        if database.get_user_by_email(email):
            st.error("An account already exists for this email address.")
            return
        try:
            database.create_user(full_name, email, hash_password(password), age)
        except sqlite3.IntegrityError:
            st.error("An account already exists for this email address.")
            return
        st.session_state.auth_notice = "Account created successfully. You can now log in."
        st.session_state.auth_mode = "login"
        st.session_state.auth_page = "login"
        st.rerun()
    st.button(
        "Back to Login",
        icon=":material/login:",
        on_click=lambda: set_auth_page("login"),
        width="stretch",
    )
    st.button("Continue as Guest", icon=":material/person:", on_click=enter_guest, width="stretch")
