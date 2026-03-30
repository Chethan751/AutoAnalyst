import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import json
import io
import smtplib
import hashlib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import plotly.express as px
from groq import Groq
from dotenv import load_dotenv
from datetime import datetime, date, timedelta

# ── Optional Excel export ─────────────────────────────────────
try:
    import openpyxl
    EXCEL_AVAILABLE = True
except ImportError:
    EXCEL_AVAILABLE = False

# ── Optional PDF export ───────────────────────────────────────
try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors as rl_colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

# ── Optional speech recognition ───────────────────────────────
try:
    import speech_recognition as sr
    SR_AVAILABLE = True
except ImportError:
    SR_AVAILABLE = False

# ── Optional sklearn for ML ───────────────────────────────────
try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False

load_dotenv()
client = Groq(api_key=os.getenv('GROQ_API_KEY'))
MODEL  = 'llama-3.3-70b-versatile'

# ══════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════
def ask_groq_fn(prompt, max_tokens=1024):
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{'role': 'user', 'content': prompt}],
        max_tokens=max_tokens
    )
    return resp.choices[0].message.content.strip()

@st.cache_resource
def load_saved_model():
    if os.path.exists('rf_model.pkl'):
        with open('rf_model.pkl', 'rb') as f:
            return pickle.load(f)
    return None

def train_on_data(df):
    if not ML_AVAILABLE:
        return None, "scikit-learn not installed"
    numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != 'Failure']
    if 'Failure' not in df.columns or len(numeric_cols) < 2:
        return None, "Need numeric sensor columns + Failure column"
    X = df[numeric_cols].fillna(df[numeric_cols].median())
    y = df['Failure']
    if y.nunique() < 2:
        return None, "Need both 0 and 1 values in Failure column"
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    acc = round(model.score(X_test, y_test) * 100, 1)
    return {'model': model, 'features': numeric_cols, 'accuracy': acc}, None

def run_prediction(df, model_data):
    if model_data is None:
        return df, False
    model    = model_data['model']
    features = model_data['features']
    le       = model_data.get('label_encoder')
    if 'Machine_Type_enc' in features:
        if 'Machine_Type' in df.columns and le is not None:
            known_types = list(le.classes_)
            df = df.copy()
            df['Machine_Type'] = df['Machine_Type'].apply(
                lambda x: x if x in known_types else known_types[0]
            )
            df['Machine_Type_enc'] = le.transform(df['Machine_Type'])
        else:
            df = df.copy()
            df['Machine_Type_enc'] = 0
    valid_features = [f for f in features if f in df.columns]
    if len(valid_features) < 2:
        return df, False
    X = df[valid_features].fillna(df[valid_features].median())
    df = df.copy()
    df['Failure_Probability_pct'] = (model.predict_proba(X)[:, 1] * 100).round(1)
    df['Risk_Level'] = pd.cut(
        df['Failure_Probability_pct'],
        bins=[0, 30, 60, 100],
        labels=['LOW', 'MEDIUM', 'HIGH']
    )
    return df, True

# ══════════════════════════════════════════════════════════════
# ★ NEW: COST ESTIMATOR — repair cost lookup by machine type
# ══════════════════════════════════════════════════════════════
REPAIR_COSTS = {
    'Hydraulic Press':   {'repair': 4500,  'replace': 28000, 'downtime_per_hr': 350},
    'Pump':              {'repair': 1200,  'replace': 8000,  'downtime_per_hr': 150},
    'Conveyor Belt':     {'repair': 800,   'replace': 5000,  'downtime_per_hr': 120},
    'CNC Machine':       {'repair': 3000,  'replace': 45000, 'downtime_per_hr': 500},
    'Compressor':        {'repair': 2000,  'replace': 15000, 'downtime_per_hr': 200},
    'Motor':             {'repair': 600,   'replace': 3500,  'downtime_per_hr': 100},
    'Generator':         {'repair': 3500,  'replace': 22000, 'downtime_per_hr': 400},
    'Robot Arm':         {'repair': 5000,  'replace': 60000, 'downtime_per_hr': 600},
    'Machine':           {'repair': 1500,  'replace': 10000, 'downtime_per_hr': 200},
}

def get_cost_estimate(machine_type, failure_prob_pct):
    costs = REPAIR_COSTS.get(machine_type, REPAIR_COSTS['Machine'])
    risk_multiplier = 1.0 + (failure_prob_pct / 100) * 0.5
    est_repair   = round(costs['repair'] * risk_multiplier)
    est_replace  = costs['replace']
    est_downtime = round(costs['downtime_per_hr'] * (4 + failure_prob_pct / 20))  # 4–9 hrs
    return est_repair, est_replace, est_downtime

# ══════════════════════════════════════════════════════════════
# ★ ROLE-BASED ACCESS — user accounts & session auth
# ══════════════════════════════════════════════════════════════
ROLES = {
    'admin':    {'label': 'Admin',    'emoji': '🛡️',  'color': '#8b5cf6'},
    'manager':  {'label': 'Manager',  'emoji': '📊',  'color': '#3b82f6'},
    'operator': {'label': 'Operator', 'emoji': '👷',  'color': '#22c55e'},
}

# Default user accounts — in production replace with a real auth system
DEFAULT_USERS = {
    'admin':   {'password': hashlib.md5(b'admin123').hexdigest(),   'role': 'admin',   'name': 'Admin User'},
    'manager': {'password': hashlib.md5(b'manager123').hexdigest(), 'role': 'manager', 'name': 'Plant Manager'},
    'operator':{'password': hashlib.md5(b'op123').hexdigest(),      'role': 'operator','name': 'Floor Operator'},
}

def get_users():
    if 'user_accounts' not in st.session_state:
        st.session_state.user_accounts = dict(DEFAULT_USERS)
    return st.session_state.user_accounts

def current_role():
    return st.session_state.get('auth_role', 'operator')

def current_user_name():
    return st.session_state.get('auth_name', 'Guest')

def can(permission):
    """Check if current role has a permission."""
    perms = {
        'admin':   {'view_alerts','view_kpi','view_cost','configure','manage_users','email_config','export','annotate','schedule'},
        'manager': {'view_alerts','view_kpi','view_cost','email_config','export','annotate','schedule'},
        'operator':{'view_alerts','annotate','schedule','export'},
    }
    return permission in perms.get(current_role(), set())


# ══════════════════════════════════════════════════════════════
# ★ TEAM ANNOTATIONS — per-machine notes store
# ══════════════════════════════════════════════════════════════
def init_annotations():
    if 'machine_annotations' not in st.session_state:
        st.session_state.machine_annotations = {}   # {machine_id: [note_dict, ...]}

def add_annotation(machine_id, note, author, role):
    init_annotations()
    if machine_id not in st.session_state.machine_annotations:
        st.session_state.machine_annotations[machine_id] = []
    st.session_state.machine_annotations[machine_id].append({
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M'),
        'author':    author,
        'role':      role,
        'note':      note,
    })

def get_annotations(machine_id):
    init_annotations()
    return st.session_state.machine_annotations.get(machine_id, [])


# ══════════════════════════════════════════════════════════════
# ★ PDF / EXCEL EXPORT HELPERS
# ══════════════════════════════════════════════════════════════
def build_excel(df_data, schedule_data, history_data):
    """Return Excel bytes with 3 sheets: Fleet Status, Schedule, History."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine='openpyxl') as writer:
        df_data.to_excel(writer, sheet_name='Fleet Status', index=False)
        if schedule_data:
            pd.DataFrame(schedule_data).to_excel(writer, sheet_name='Maintenance Schedule', index=False)
        if history_data:
            pd.DataFrame(history_data).to_excel(writer, sheet_name='Maintenance History', index=False)
        # Style the Fleet Status sheet
        ws = writer.sheets['Fleet Status']
        for col in ws.columns:
            max_len = max((len(str(cell.value)) for cell in col if cell.value), default=10)
            ws.column_dimensions[col[0].column_letter].width = min(max_len + 4, 40)
    buf.seek(0)
    return buf.getvalue()


def build_pdf_report(report_text, fleet_summary, top_machines_df):
    """Return PDF bytes for the maintenance report."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4,
                            leftMargin=20*mm, rightMargin=20*mm,
                            topMargin=20*mm, bottomMargin=20*mm)
    styles = getSampleStyleSheet()
    story  = []

    # Title
    title_style = ParagraphStyle('title', parent=styles['Title'],
                                  fontSize=20, textColor=rl_colors.HexColor('#F97316'),
                                  spaceAfter=6)
    story.append(Paragraph("⚙️ AutoAnalyst — Maintenance Report", title_style))
    story.append(Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
                            styles['Normal']))
    story.append(HRFlowable(width="100%", thickness=1, color=rl_colors.HexColor('#F97316')))
    story.append(Spacer(1, 8*mm))

    # Fleet summary table
    if fleet_summary:
        story.append(Paragraph("Fleet Summary", styles['Heading2']))
        tdata = [['Metric', 'Value']] + [[k, str(v)] for k, v in fleet_summary.items()]
        t = Table(tdata, colWidths=[80*mm, 80*mm])
        t.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), rl_colors.HexColor('#1e3a5f')),
            ('TEXTCOLOR',  (0,0), (-1,0), rl_colors.white),
            ('FONTNAME',   (0,0), (-1,0), 'Helvetica-Bold'),
            ('ROWBACKGROUNDS', (0,1), (-1,-1), [rl_colors.HexColor('#f0f4ff'), rl_colors.white]),
            ('GRID',       (0,0), (-1,-1), 0.5, rl_colors.HexColor('#cccccc')),
            ('FONTSIZE',   (0,0), (-1,-1), 10),
            ('PADDING',    (0,0), (-1,-1), 6),
        ]))
        story.append(t)
        story.append(Spacer(1, 8*mm))

    # Top critical machines
    if top_machines_df is not None and len(top_machines_df) > 0:
        story.append(Paragraph("Top Critical Machines", styles['Heading2']))
        cols = [c for c in ['Machine_ID','Machine_Type','Failure_Probability_pct','Risk_Level','Temperature_C','Health_Score'] if c in top_machines_df.columns]
        tdata = [cols] + top_machines_df[cols].head(10).values.tolist()
        t2 = Table(tdata)
        t2.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), rl_colors.HexColor('#7f1d1d')),
            ('TEXTCOLOR',  (0,0), (-1,0), rl_colors.white),
            ('FONTNAME',   (0,0), (-1,0), 'Helvetica-Bold'),
            ('ROWBACKGROUNDS', (0,1), (-1,-1), [rl_colors.HexColor('#fff1f0'), rl_colors.white]),
            ('GRID',       (0,0), (-1,-1), 0.5, rl_colors.HexColor('#cccccc')),
            ('FONTSIZE',   (0,0), (-1,-1), 9),
            ('PADDING',    (0,0), (-1,-1), 5),
        ]))
        story.append(t2)
        story.append(Spacer(1, 8*mm))

    # Report body
    story.append(Paragraph("AI Analysis", styles['Heading2']))
    for line in report_text.split("\n"):
        if line.strip():
            story.append(Paragraph(line, styles['Normal']))
            story.append(Spacer(1, 2*mm))

    doc.build(story)
    buf.seek(0)
    return buf.getvalue()


# ══════════════════════════════════════════════════════════════
# ★ EMAIL REPORT HELPER
# ══════════════════════════════════════════════════════════════
def send_email_report(smtp_host, smtp_port, smtp_user, smtp_pass,
                      recipients, subject, body_html, attachment_bytes=None, attachment_name="report.txt"):
    """Send an HTML email with optional attachment via SMTP."""
    msg = MIMEMultipart('mixed')
    msg['From']    = smtp_user
    msg['To']      = ', '.join(recipients)
    msg['Subject'] = subject

    html_part = MIMEText(body_html, 'html')
    msg.attach(html_part)

    if attachment_bytes:
        from email.mime.base import MIMEBase
        from email import encoders
        part = MIMEBase('application', 'octet-stream')
        part.set_payload(attachment_bytes)
        encoders.encode_base64(part)
        part.add_header('Content-Disposition', f'attachment; filename="{attachment_name}"')
        msg.attach(part)

    with smtplib.SMTP(smtp_host, smtp_port) as server:
        server.ehlo()
        server.starttls()
        server.login(smtp_user, smtp_pass)
        server.sendmail(smtp_user, recipients, msg.as_string())


# ══════════════════════════════════════════════════════════════
# ★ NEW: MAINTENANCE HISTORY — session-state based log store
# ══════════════════════════════════════════════════════════════
def init_maintenance_history():
    if 'maintenance_history' not in st.session_state:
        st.session_state.maintenance_history = []

def add_history_entry(machine_id, machine_type, action, technician, notes, before_health, after_health):
    st.session_state.maintenance_history.append({
        'timestamp':     datetime.now().strftime('%Y-%m-%d %H:%M'),
        'machine_id':    machine_id,
        'machine_type':  machine_type,
        'action':        action,
        'technician':    technician,
        'notes':         notes,
        'before_health': before_health,
        'after_health':  after_health,
        'delta':         round(after_health - before_health, 1),
    })

# ══════════════════════════════════════════════════════════════
# ★ NEW: MAINTENANCE SCHEDULING — session-state task store
# ══════════════════════════════════════════════════════════════
def init_schedule():
    if 'maintenance_schedule' not in st.session_state:
        st.session_state.maintenance_schedule = []

def add_schedule_entry(machine_id, machine_type, task, scheduled_date, crew, est_downtime_hrs, priority):
    st.session_state.maintenance_schedule.append({
        'id':              len(st.session_state.maintenance_schedule) + 1,
        'machine_id':      machine_id,
        'machine_type':    machine_type,
        'task':            task,
        'scheduled_date':  str(scheduled_date),
        'crew':            crew,
        'est_downtime_hrs': est_downtime_hrs,
        'priority':        priority,
        'status':          'Scheduled',
    })

# ══════════════════════════════════════════════════════════════
# 16 INDIAN LANGUAGES
# ══════════════════════════════════════════════════════════════
LANGUAGES = {
    'English': {
        'code': 'en-IN',
        'welcome': 'Welcome', 'name_input': 'Enter your name to begin:',
        'upload': 'Upload your Factory Sensor CSV',
        'sample': '📋 Using sample factory data. Upload your own CSV above!',
        'kpi': '📊 Key Performance Indicators',
        'risk': '🚨 Machine Risk Alerts',
        'charts': '📈 Visual Analytics',
        'ai_section': '💬 Ask AI About Your Machines',
        'report_title': '📝 AI Maintenance Report',
        'report_btn': 'Generate Full Report 📋',
        'ask_btn': 'Ask AI 🤖', 'thinking': 'AI is thinking...',
        'generating': 'Generating report...',
        'history': '📜 Chat History',
        'voice_btn': '🎤 Speak Your Question',
        'listening': '🎤 Listening... Speak now!',
        'heard': 'Heard', 'no_speech': 'No speech detected. Try again!',
        'type_question': 'Or type your question here:',
        'chat_title': '💬 Chat with AI Bot',
        'chat_hello': '👋 Hello! Ask me anything about your machines!',
        'chat_placeholder': 'Type your question...',
        'chat_send': 'Send ➤', 'chat_clear': 'Clear 🗑️',
        'lang_label': '🌍 Select Language',
        'no_delay': '✅ All machines operating normally!',
        'sidebar_desc': 'AI-Powered Predictive Maintenance Platform',
        'suggestions': [
            'Which machines need immediate maintenance?',
            'What is causing high failure risk?',
            'Which machine type fails most?',
            'What maintenance actions do you recommend?'
        ],
        'report_prompt': 'Write a professional executive maintenance report in English.',
        'ml_training': '🤖 Training ML model on your data...',
        'ml_ready': '✅ Random Forest model trained!',
        'tab1': '🔮 Failure Probability', 'tab2': '🌡️ Temp vs Vibration',
        'tab3': '💚 Health Distribution', 'tab4': '⏱️ Runtime Analysis',
        'tab5': '🏭 Machine Type Risk',
    },
    'ಕನ್ನಡ': {
        'code': 'kn-IN',
        'welcome': 'ಸ್ವಾಗತ', 'name_input': 'ಪ್ರಾರಂಭಿಸಲು ನಿಮ್ಮ ಹೆಸರು ನಮೂದಿಸಿ:',
        'upload': 'ನಿಮ್ಮ ಫ್ಯಾಕ್ಟರಿ CSV ಅಪ್ಲೋಡ್ ಮಾಡಿ',
        'sample': '📋 ಮಾದರಿ ಡೇಟಾ ಬಳಸಲಾಗುತ್ತಿದೆ!',
        'kpi': '📊 ಪ್ರಮುಖ ಕಾರ್ಯಕ್ಷಮತೆ ಸೂಚಕಗಳು',
        'risk': '🚨 ಯಂತ್ರ ಅಪಾಯದ ಎಚ್ಚರಿಕೆಗಳು',
        'charts': '📈 ದೃಶ್ಯ ವಿಶ್ಲೇಷಣೆ',
        'ai_section': '💬 ನಿಮ್ಮ ಯಂತ್ರಗಳ ಬಗ್ಗೆ AI ಕೇಳಿ',
        'report_title': '📝 AI ನಿರ್ವಹಣಾ ವರದಿ',
        'report_btn': 'ಸಂಪೂರ್ಣ ವರದಿ ರಚಿಸಿ 📋',
        'ask_btn': 'AI ಕೇಳಿ 🤖', 'thinking': 'AI ಯೋಚಿಸುತ್ತಿದೆ...',
        'generating': 'ವರದಿ ರಚಿಸಲಾಗುತ್ತಿದೆ...',
        'history': '📜 ಚಾಟ್ ಇತಿಹಾಸ',
        'voice_btn': '🎤 ನಿಮ್ಮ ಪ್ರಶ್ನೆ ಮಾತನಾಡಿ',
        'listening': '🎤 ಆಲಿಸುತ್ತಿದೆ... ಈಗ ಮಾತನಾಡಿ!',
        'heard': 'ಕೇಳಿಸಿತು', 'no_speech': 'ಮಾತು ಕೇಳಿಸಲಿಲ್ಲ!',
        'type_question': 'ಅಥವಾ ಪ್ರಶ್ನೆ ಟೈಪ್ ಮಾಡಿ:',
        'chat_title': '💬 AI ಬಾಟ್ ಜೊತೆ ಮಾತನಾಡಿ',
        'chat_hello': '👋 ನಮಸ್ಕಾರ! ಯಾವುದೇ ಪ್ರಶ್ನೆ ಕೇಳಿ!',
        'chat_placeholder': 'ಪ್ರಶ್ನೆ ಟೈಪ್ ಮಾಡಿ...',
        'chat_send': 'ಕಳುಹಿಸಿ ➤', 'chat_clear': 'ತೆರವುಗೊಳಿಸಿ 🗑️',
        'lang_label': '🌍 ಭಾಷೆ ಆಯ್ಕೆ ಮಾಡಿ',
        'no_delay': '✅ ಎಲ್ಲಾ ಯಂತ್ರಗಳು ಸಾಮಾನ್ಯವಾಗಿ ಕಾರ್ಯನಿರ್ವಹಿಸುತ್ತಿವೆ!',
        'sidebar_desc': 'AI ಆಧಾರಿತ ಭವಿಷ್ಯಸೂಚಕ ನಿರ್ವಹಣಾ ವೇದಿಕೆ',
        'suggestions': [
            'ಯಾವ ಯಂತ್ರಗಳಿಗೆ ತಕ್ಷಣ ನಿರ್ವಹಣೆ ಬೇಕು?',
            'ಹೆಚ್ಚಿನ ವೈಫಲ್ಯ ಅಪಾಯಕ್ಕೆ ಕಾರಣವೇನು?',
            'ಯಾವ ಯಂತ್ರ ಪ್ರಕಾರ ಹೆಚ್ಚು ವಿಫಲವಾಗುತ್ತದೆ?',
            'ನೀವು ಯಾವ ನಿರ್ವಹಣಾ ಕ್ರಮಗಳನ್ನು ಶಿಫಾರಸು ಮಾಡುತ್ತೀರಿ?'
        ],
        'report_prompt': 'ಕನ್ನಡದಲ್ಲಿ ವೃತ್ತಿಪರ ನಿರ್ವಹಣಾ ವರದಿ ಬರೆಯಿರಿ.',
        'ml_training': '🤖 ML ಮಾದರಿ ತರಬೇತಿ ನೀಡಲಾಗುತ್ತಿದೆ...',
        'ml_ready': '✅ Random Forest ಮಾದರಿ ತಯಾರಾಗಿದೆ!',
        'tab1': '🔮 ವೈಫಲ್ಯ ಸಂಭಾವ್ಯತೆ', 'tab2': '🌡️ ತಾಪಮಾನ vs ಕಂಪನ',
        'tab3': '💚 ಆರೋಗ್ಯ ವಿತರಣೆ', 'tab4': '⏱️ ರನ್‌ಟೈಮ್ ವಿಶ್ಲೇಷಣೆ',
        'tab5': '🏭 ಯಂತ್ರ ಪ್ರಕಾರ ಅಪಾಯ',
    },
    'हिंदी': {
        'code': 'hi-IN',
        'welcome': 'स्वागत है', 'name_input': 'शुरू करने के लिए अपना नाम दर्ज करें:',
        'upload': 'अपनी फ़ैक्टरी CSV अपलोड करें',
        'sample': '📋 नमूना फ़ैक्टरी डेटा उपयोग हो रहा है!',
        'kpi': '📊 मुख्य प्रदर्शन संकेतक',
        'risk': '🚨 मशीन जोखिम अलर्ट',
        'charts': '📈 दृश्य विश्लेषण',
        'ai_section': '💬 AI से अपनी मशीनों के बारे में पूछें',
        'report_title': '📝 AI रखरखाव रिपोर्ट',
        'report_btn': 'पूरी रिपोर्ट बनाएं 📋',
        'ask_btn': 'AI से पूछें 🤖', 'thinking': 'AI सोच रहा है...',
        'generating': 'रिपोर्ट बनाई जा रही है...',
        'history': '📜 चैट इतिहास',
        'voice_btn': '🎤 अपना प्रश्न बोलें',
        'listening': '🎤 सुन रहा है... अभी बोलें!',
        'heard': 'सुना', 'no_speech': 'कोई आवाज नहीं मिली!',
        'type_question': 'या अपना प्रश्न टाइप करें:',
        'chat_title': '💬 AI बॉट से बात करें',
        'chat_hello': '👋 नमस्ते! कुछ भी पूछें!',
        'chat_placeholder': 'प्रश्न टाइप करें...',
        'chat_send': 'भेजें ➤', 'chat_clear': 'साफ करें 🗑️',
        'lang_label': '🌍 भाषा चुनें',
        'no_delay': '✅ सभी मशीनें सामान्य रूप से काम कर रही हैं!',
        'sidebar_desc': 'AI-संचालित पूर्वानुमान रखरखाव प्लेटफ़ॉर्म',
        'suggestions': [
            'किन मशीनों को तुरंत रखरखाव चाहिए?',
            'उच्च विफलता जोखिम का कारण क्या है?',
            'कौन सा मशीन प्रकार सबसे ज्यादा विफल होता है?',
            'आप क्या रखरखाव सुझाते हैं?'
        ],
        'report_prompt': 'हिंदी में पेशेवर रखरखाव रिपोर्ट लिखें।',
        'ml_training': '🤖 ML मॉडल प्रशिक्षित हो रहा है...',
        'ml_ready': '✅ Random Forest मॉडल तैयार!',
        'tab1': '🔮 विफलता संभावना', 'tab2': '🌡️ तापमान vs कंपन',
        'tab3': '💚 स्वास्थ्य वितरण', 'tab4': '⏱️ रनटाइम विश्लेषण',
        'tab5': '🏭 मशीन प्रकार जोखिम',
    },
    'தமிழ்': {
        'code': 'ta-IN',
        'welcome': 'வரவேற்கிறோம்', 'name_input': 'தொடங்க உங்கள் பெயரை உள்ளிடுக:',
        'upload': 'உங்கள் தொழிற்சாலை CSV பதிவேற்றுக',
        'sample': '📋 மாதிரி தொழிற்சாலை தரவு பயன்படுத்தப்படுகிறது!',
        'kpi': '📊 முக்கிய செயல்திறன் குறிகாட்டிகள்',
        'risk': '🚨 இயந்திர ஆபத்து எச்சரிக்கைகள்',
        'charts': '📈 காட்சி பகுப்பாய்வு',
        'ai_section': '💬 உங்கள் இயந்திரங்களைப் பற்றி AI ஐ கேளுங்கள்',
        'report_title': '📝 AI பராமரிப்பு அறிக்கை',
        'report_btn': 'முழு அறிக்கை உருவாக்கு 📋',
        'ask_btn': 'AI ஐ கேளுங்கள் 🤖', 'thinking': 'AI யோசிக்கிறது...',
        'generating': 'அறிக்கை உருவாக்கப்படுகிறது...',
        'history': '📜 அரட்டை வரலாறு',
        'voice_btn': '🎤 உங்கள் கேள்வியை பேசுங்கள்',
        'listening': '🎤 கேட்கிறது... இப்போது பேசுங்கள்!',
        'heard': 'கேட்டது', 'no_speech': 'பேச்சு கண்டறியப்படவில்லை!',
        'type_question': 'அல்லது உங்கள் கேள்வியை தட்டச்சு செய்யுங்கள்:',
        'chat_title': '💬 AI போட் உடன் பேசுங்கள்',
        'chat_hello': '👋 வணக்கம்! எதையும் கேளுங்கள்!',
        'chat_placeholder': 'கேள்வியை தட்டச்சு செய்யுங்கள்...',
        'chat_send': 'அனுப்பு ➤', 'chat_clear': 'அழி 🗑️',
        'lang_label': '🌍 மொழியை தேர்ந்தெடுங்கள்',
        'no_delay': '✅ அனைத்து இயந்திரங்களும் சாதாரணமாக இயங்குகின்றன!',
        'sidebar_desc': 'AI-இயக்கப்படும் முன்கூட்டிய பராமரிப்பு தளம்',
        'suggestions': [
            'எந்த இயந்திரங்களுக்கு உடனடி பராமரிப்பு தேவை?',
            'அதிக தோல்வி ஆபத்துக்கு என்ன காரணம்?',
            'எந்த இயந்திர வகை அதிகம் தோல்வியடைகிறது?',
            'என்ன பராமரிப்பு நடவடிக்கைகளை பரிந்துரைக்கிறீர்கள்?'
        ],
        'report_prompt': 'தமிழில் தொழில்முறை பராமரிப்பு அறிக்கை எழுதுங்கள்.',
        'ml_training': '🤖 ML மாதிரி பயிற்சி அளிக்கப்படுகிறது...',
        'ml_ready': '✅ Random Forest மாதிரி தயார்!',
        'tab1': '🔮 தோல்வி நிகழ்தகவு', 'tab2': '🌡️ வெப்பம் vs அதிர்வு',
        'tab3': '💚 சுகாதார விநியோகம்', 'tab4': '⏱️ இயக்க நேர பகுப்பாய்வு',
        'tab5': '🏭 இயந்திர வகை ஆபத்து',
    },
    'తెలుగు': {
        'code': 'te-IN',
        'welcome': 'స్వాగతం', 'name_input': 'ప్రారంభించడానికి మీ పేరు నమోదు చేయండి:',
        'upload': 'మీ ఫ్యాక్టరీ CSV అప్లోడ్ చేయండి',
        'sample': '📋 నమూనా ఫ్యాక్టరీ డేటా ఉపయోగించబడుతోంది!',
        'kpi': '📊 కీలక పనితీరు సూచికలు',
        'risk': '🚨 మెషిన్ రిస్క్ హెచ్చరికలు',
        'charts': '📈 దృశ్య విశ్లేషణ',
        'ai_section': '💬 మీ మెషీన్ల గురించి AI ని అడగండి',
        'report_title': '📝 AI నిర్వహణ నివేదిక',
        'report_btn': 'పూర్తి నివేదిక రూపొందించు 📋',
        'ask_btn': 'AI అడగండి 🤖', 'thinking': 'AI ఆలోచిస్తోంది...',
        'generating': 'నివేదిక రూపొందించబడుతోంది...',
        'history': '📜 చాట్ చరిత్ర',
        'voice_btn': '🎤 మీ ప్రశ్న మాట్లాడండి',
        'listening': '🎤 వింటున్నాను... ఇప్పుడు మాట్లాడండి!',
        'heard': 'విన్నాను', 'no_speech': 'మాట వినబడలేదు!',
        'type_question': 'లేదా మీ ప్రశ్న టైప్ చేయండి:',
        'chat_title': '💬 AI బాట్ తో మాట్లాడండి',
        'chat_hello': '👋 నమస్కారం! ఏదైనా అడగండి!',
        'chat_placeholder': 'ప్రశ్న టైప్ చేయండి...',
        'chat_send': 'పంపండి ➤', 'chat_clear': 'తొలగించు 🗑️',
        'lang_label': '🌍 భాష ఎంచుకోండి',
        'no_delay': '✅ అన్ని మెషీన్లు సాధారణంగా పని చేస్తున్నాయి!',
        'sidebar_desc': 'AI-ఆధారిత అంచనా నిర్వహణ వేదిక',
        'suggestions': [
            'ఏ మెషీన్లకు తక్షణ నిర్వహణ అవసరం?',
            'అధిక వైఫల్య ప్రమాదానికి కారణం ఏమిటి?',
            'ఏ మెషీన్ రకం అత్యధికంగా విఫలమవుతుంది?',
            'మీరు ఏ నిర్వహణ చర్యలు సిఫారసు చేస్తున్నారు?'
        ],
        'report_prompt': 'తెలుగులో వృత్తిపరమైన నిర్వహణ నివేదిక రాయండి.',
        'ml_training': '🤖 ML మోడల్ శిక్షణ పొందుతోంది...',
        'ml_ready': '✅ Random Forest మోడల్ సిద్ధం!',
        'tab1': '🔮 వైఫల్య సంభావ్యత', 'tab2': '🌡️ ఉష్ణోగ్రత vs కంపనం',
        'tab3': '💚 ఆరోగ్య పంపిణీ', 'tab4': '⏱️ రన్‌టైమ్ విశ్లేషణ',
        'tab5': '🏭 మెషీన్ రకం ప్రమాదం',
    },
    'മലയാളം': {
        'code': 'ml-IN',
        'welcome': 'സ്വാഗതം', 'name_input': 'ആരംഭിക്കാൻ നിങ്ങളുടെ പേര് നൽകുക:',
        'upload': 'നിങ്ങളുടെ ഫാക്ടറി CSV അപ്‌ലോഡ് ചെയ്യുക',
        'sample': '📋 സാമ്പിൾ ഫാക്ടറി ഡാറ്റ ഉപയോഗിക്കുന്നു!',
        'kpi': '📊 പ്രധാന പ്രകടന സൂചകങ്ങൾ',
        'risk': '🚨 മെഷീൻ അപകട മുന്നറിയിപ്പുകൾ',
        'charts': '📈 ദൃശ്യ വിശകലനം',
        'ai_section': '💬 നിങ്ങളുടെ മെഷീനുകളെ കുറിച്ച് AI യോട് ചോദിക്കുക',
        'report_title': '📝 AI അറ്റകുറ്റ റിപ്പോർട്ട്',
        'report_btn': 'പൂർണ്ണ റിപ്പോർട്ട് ഉണ്ടാക്കുക 📋',
        'ask_btn': 'AI യോട് ചോദിക്കുക 🤖', 'thinking': 'AI ചിന്തിക്കുന്നു...',
        'generating': 'റിപ്പോർട്ട് ഉണ്ടാക്കുന്നു...',
        'history': '📜 ചാറ്റ് ചരിത്രം',
        'voice_btn': '🎤 നിങ്ങളുടെ ചോദ്യം പറയുക',
        'listening': '🎤 ശ്രദ്ധിക്കുന്നു... ഇപ്പോൾ പറയുക!',
        'heard': 'കേട്ടു', 'no_speech': 'ശബ്ദം കണ്ടെത്തിയില്ല!',
        'type_question': 'അല്ലെങ്കിൽ നിങ്ങളുടെ ചോദ്യം ടൈപ്പ് ചെയ്യുക:',
        'chat_title': '💬 AI ബോട്ടുമായി സംസാരിക്കുക',
        'chat_hello': '👋 നമസ്കാരം! എന്തും ചോദിക്കൂ!',
        'chat_placeholder': 'ചോദ്യം ടൈപ്പ് ചെയ്യുക...',
        'chat_send': 'അയക്കുക ➤', 'chat_clear': 'മായ്ക്കുക 🗑️',
        'lang_label': '🌍 ഭാഷ തിരഞ്ഞെടുക്കുക',
        'no_delay': '✅ എല്ലാ മെഷീനുകളും സാധാരണ പ്രവർത്തിക്കുന്നു!',
        'sidebar_desc': 'AI-ശക്തിയുള്ള പ്രവചന അറ്റകുറ്റ പ്ലാറ്റ്ഫോം',
        'suggestions': [
            'ഏത് മെഷീനുകൾക്ക് ഉടനടി അറ്റകുറ്റം ആവശ്യമാണ്?',
            'ഉയർന്ന പരാജയ അപകടത്തിന് കാരണം എന്താണ്?',
            'ഏത് മെഷീൻ തരം ഏറ്റവും കൂടുതൽ പരാജയപ്പെടുന്നു?',
            'ഏത് അറ്റകുറ്റ നടപടികൾ ശുപാർശ ചെയ്യുന്നു?'
        ],
        'report_prompt': 'മലയാളത്തിൽ പ്രൊഫഷണൽ അറ്റകുറ്റ റിപ്പോർട്ട് എഴുതുക.',
        'ml_training': '🤖 ML മോഡൽ പരിശീലിപ്പിക്കുന്നു...',
        'ml_ready': '✅ Random Forest മോഡൽ തയ്യാർ!',
        'tab1': '🔮 പരാജയ സാധ്യത', 'tab2': '🌡️ ഊഷ്മാവ് vs കമ്പനം',
        'tab3': '💚 ആരോഗ്യ വിതരണം', 'tab4': '⏱️ റൺടൈം വിശകലനം',
        'tab5': '🏭 മെഷീൻ തരം അപകടം',
    },
    'বাংলা': {
        'code': 'bn-IN',
        'welcome': 'স্বাগতম', 'name_input': 'শুরু করতে আপনার নাম লিখুন:',
        'upload': 'আপনার ফ্যাক্টরি CSV আপলোড করুন',
        'sample': '📋 নমুনা ফ্যাক্টরি ডেটা ব্যবহার হচ্ছে!',
        'kpi': '📊 মূল কর্মক্ষমতা সূচক',
        'risk': '🚨 মেশিন ঝুঁকি সতর্কতা',
        'charts': '📈 দৃশ্য বিশ্লেষণ',
        'ai_section': '💬 আপনার মেশিন সম্পর্কে AI কে জিজ্ঞাসা করুন',
        'report_title': '📝 AI রক্ষণাবেক্ষণ প্রতিবেদন',
        'report_btn': 'সম্পূর্ণ প্রতিবেদন তৈরি করুন 📋',
        'ask_btn': 'AI কে জিজ্ঞাসা করুন 🤖', 'thinking': 'AI ভাবছে...',
        'generating': 'প্রতিবেদন তৈরি হচ্ছে...',
        'history': '📜 চ্যাট ইতিহাস',
        'voice_btn': '🎤 আপনার প্রশ্ন বলুন',
        'listening': '🎤 শুনছি... এখন বলুন!',
        'heard': 'শুনলাম', 'no_speech': 'কোন কথা শোনা যায়নি!',
        'type_question': 'অথবা আপনার প্রশ্ন টাইপ করুন:',
        'chat_title': '💬 AI বটের সাথে কথা বলুন',
        'chat_hello': '👋 নমস্কার! যেকোনো প্রশ্ন করুন!',
        'chat_placeholder': 'প্রশ্ন টাইপ করুন...',
        'chat_send': 'পাঠান ➤', 'chat_clear': 'মুছুন 🗑️',
        'lang_label': '🌍 ভাষা নির্বাচন করুন',
        'no_delay': '✅ সব মেশিন স্বাভাবিকভাবে কাজ করছে!',
        'sidebar_desc': 'AI-চালিত ভবিষ্যদ্বাণীমূলক রক্ষণাবেক্ষণ প্ল্যাটফর্ম',
        'suggestions': [
            'কোন মেশিনগুলোর তাৎক্ষণিক রক্ষণাবেক্ষণ দরকার?',
            'উচ্চ ব্যর্থতার ঝুঁকির কারণ কী?',
            'কোন মেশিনের ধরন সবচেয়ে বেশি ব্যর্থ হয়?',
            'আপনি কী রক্ষণাবেক্ষণ পদক্ষেপ সুপারিশ করেন?'
        ],
        'report_prompt': 'বাংলায় পেশাদার রক্ষণাবেক্ষণ প্রতিবেদন লিখুন।',
        'ml_training': '🤖 ML মডেল প্রশিক্ষিত হচ্ছে...',
        'ml_ready': '✅ Random Forest মডেল প্রস্তুত!',
        'tab1': '🔮 ব্যর্থতার সম্ভাবনা', 'tab2': '🌡️ তাপমাত্রা vs কম্পন',
        'tab3': '💚 স্বাস্থ্য বিতরণ', 'tab4': '⏱️ রানটাইম বিশ্লেষণ',
        'tab5': '🏭 মেশিন টাইপ ঝুঁকি',
    },
    'ਪੰਜਾਬੀ': {
        'code': 'pa-IN',
        'welcome': 'ਜੀ ਆਇਆਂ ਨੂੰ', 'name_input': 'ਸ਼ੁਰੂ ਕਰਨ ਲਈ ਆਪਣਾ ਨਾਮ ਦਰਜ ਕਰੋ:',
        'upload': 'ਆਪਣੀ ਫੈਕਟਰੀ CSV ਅਪਲੋਡ ਕਰੋ',
        'sample': '📋 ਨਮੂਨਾ ਫੈਕਟਰੀ ਡੇਟਾ ਵਰਤਿਆ ਜਾ ਰਿਹਾ ਹੈ!',
        'kpi': '📊 ਮੁੱਖ ਪ੍ਰਦਰਸ਼ਨ ਸੂਚਕ',
        'risk': '🚨 ਮਸ਼ੀਨ ਜੋਖਮ ਚੇਤਾਵਨੀਆਂ',
        'charts': '📈 ਵਿਜ਼ੂਅਲ ਵਿਸ਼ਲੇਸ਼ਣ',
        'ai_section': '💬 ਆਪਣੀਆਂ ਮਸ਼ੀਨਾਂ ਬਾਰੇ AI ਤੋਂ ਪੁੱਛੋ',
        'report_title': '📝 AI ਰੱਖ-ਰਖਾਅ ਰਿਪੋਰਟ',
        'report_btn': 'ਪੂਰੀ ਰਿਪੋਰਟ ਬਣਾਓ 📋',
        'ask_btn': 'AI ਤੋਂ ਪੁੱਛੋ 🤖', 'thinking': 'AI ਸੋਚ ਰਿਹਾ ਹੈ...',
        'generating': 'ਰਿਪੋਰਟ ਬਣਾਈ ਜਾ ਰਹੀ ਹੈ...',
        'history': '📜 ਚੈਟ ਇਤਿਹਾਸ',
        'voice_btn': '🎤 ਆਪਣਾ ਸਵਾਲ ਬੋਲੋ',
        'listening': '🎤 ਸੁਣ ਰਿਹਾ ਹਾਂ... ਹੁਣ ਬੋਲੋ!',
        'heard': 'ਸੁਣਿਆ', 'no_speech': 'ਕੋਈ ਆਵਾਜ਼ ਨਹੀਂ ਮਿਲੀ!',
        'type_question': 'ਜਾਂ ਆਪਣਾ ਸਵਾਲ ਟਾਈਪ ਕਰੋ:',
        'chat_title': '💬 AI ਬੋਟ ਨਾਲ ਗੱਲ ਕਰੋ',
        'chat_hello': '👋 ਸਤ ਸ੍ਰੀ ਅਕਾਲ! ਕੁਝ ਵੀ ਪੁੱਛੋ!',
        'chat_placeholder': 'ਸਵਾਲ ਟਾਈਪ ਕਰੋ...',
        'chat_send': 'ਭੇਜੋ ➤', 'chat_clear': 'ਸਾਫ਼ ਕਰੋ 🗑️',
        'lang_label': '🌍 ਭਾਸ਼ਾ ਚੁਣੋ',
        'no_delay': '✅ ਸਾਰੀਆਂ ਮਸ਼ੀਨਾਂ ਆਮ ਤੌਰ ਤੇ ਕੰਮ ਕਰ ਰਹੀਆਂ ਹਨ!',
        'sidebar_desc': 'AI-ਸੰਚਾਲਿਤ ਭਵਿੱਖਬਾਣੀ ਰੱਖ-ਰਖਾਅ ਪਲੇਟਫਾਰਮ',
        'suggestions': [
            'ਕਿਹੜੀਆਂ ਮਸ਼ੀਨਾਂ ਨੂੰ ਤੁਰੰਤ ਰੱਖ-ਰਖਾਅ ਚਾਹੀਦਾ ਹੈ?',
            'ਉੱਚ ਅਸਫਲਤਾ ਜੋਖਮ ਦਾ ਕਾਰਨ ਕੀ ਹੈ?',
            'ਕਿਹੜਾ ਮਸ਼ੀਨ ਕਿਸਮ ਸਭ ਤੋਂ ਵੱਧ ਅਸਫਲ ਹੁੰਦਾ ਹੈ?',
            'ਤੁਸੀਂ ਕਿਹੜੇ ਰੱਖ-ਰਖਾਅ ਉਪਾਅ ਸੁਝਾਉਂਦੇ ਹੋ?'
        ],
        'report_prompt': 'ਪੰਜਾਬੀ ਵਿੱਚ ਪੇਸ਼ੇਵਰ ਰੱਖ-ਰਖਾਅ ਰਿਪੋਰਟ ਲਿਖੋ।',
        'ml_training': '🤖 ML ਮਾਡਲ ਸਿਖਲਾਈ ਦਿੱਤੀ ਜਾ ਰਹੀ ਹੈ...',
        'ml_ready': '✅ Random Forest ਮਾਡਲ ਤਿਆਰ!',
        'tab1': '🔮 ਅਸਫਲਤਾ ਸੰਭਾਵਨਾ', 'tab2': '🌡️ ਤਾਪਮਾਨ vs ਕੰਬਣੀ',
        'tab3': '💚 ਸਿਹਤ ਵੰਡ', 'tab4': '⏱️ ਰਨਟਾਈਮ ਵਿਸ਼ਲੇਸ਼ਣ',
        'tab5': '🏭 ਮਸ਼ੀਨ ਕਿਸਮ ਜੋਖਮ',
    },
    'ગુજરાતી': {
        'code': 'gu-IN',
        'welcome': 'સ્વાગત છે', 'name_input': 'શરૂ કરવા માટે તમારું નામ દાખલ કરો:',
        'upload': 'તમારી ફેક્ટરી CSV અપલોડ કરો',
        'sample': '📋 નમૂના ફેક્ટરી ડેટા વપરાઈ રહ્યો છે!',
        'kpi': '📊 મુખ્ય પ્રદર્શન સૂચકાંકો',
        'risk': '🚨 મશીન જોખમ ચેતવણીઓ',
        'charts': '📈 દ્રશ્ય વિશ્લેષણ',
        'ai_section': '💬 તમારી મશીનો વિશે AI ને પૂછો',
        'report_title': '📝 AI જાળવણી અહેવાલ',
        'report_btn': 'સંપૂર્ણ અહેવાલ બનાવો 📋',
        'ask_btn': 'AI ને પૂછો 🤖', 'thinking': 'AI વિચારી રહ્યો છે...',
        'generating': 'અહેવાલ બનાવાઈ રહ્યો છે...',
        'history': '📜 ચેટ ઇતિહાસ',
        'voice_btn': '🎤 તમારો પ્રશ્ન બોલો',
        'listening': '🎤 સાંભળી રહ્યો છું... હવે બોલો!',
        'heard': 'સાંભળ્યું', 'no_speech': 'કોઈ અવાજ મળ્યો નથી!',
        'type_question': 'અથવા તમારો પ્રશ્ન ટાઇપ કરો:',
        'chat_title': '💬 AI બૉટ સાથે વાત કરો',
        'chat_hello': '👋 નમસ્તે! કંઈ પણ પૂછો!',
        'chat_placeholder': 'પ્રશ્ન ટાઇપ કરો...',
        'chat_send': 'મોકલો ➤', 'chat_clear': 'સાફ કરો 🗑️',
        'lang_label': '🌍 ભાષા પસંદ કરો',
        'no_delay': '✅ બધી મશીનો સામાન્ય રીતે કાર્ય કરી રહી છે!',
        'sidebar_desc': 'AI-સંચાલિત ભવિષ્યવાણી જાળવણી પ્લેટફોર્મ',
        'suggestions': [
            'કઈ મશીનોને તાત્કાલિક જાળવણીની જરૂર છે?',
            'ઉચ્ચ નિષ્ફળતા જોખમ માટે શું કારણ છે?',
            'કયો મશીન પ્રકાર સૌથી વધુ નિષ્ફળ થાય છે?',
            'તમે કઈ જાળવણી ક્રિયાઓ ભલામણ કરો છો?'
        ],
        'report_prompt': 'ગુજરાતીમાં વ્યાવસાયિક જાળવણી અહેવાલ લખો.',
        'ml_training': '🤖 ML મોડેલ તાલીમ આપવામાં આવી રહ્યું છે...',
        'ml_ready': '✅ Random Forest મોડેલ તૈયાર!',
        'tab1': '🔮 નિષ્ફળતા સંભાવ્યતા', 'tab2': '🌡️ તાપમાન vs કંપન',
        'tab3': '💚 આરોગ્ય વિતરણ', 'tab4': '⏱️ રનટાઇમ વિશ્લેષણ',
        'tab5': '🏭 મશીન પ્રકાર જોખમ',
    },
    'मराठी': {
        'code': 'mr-IN',
        'welcome': 'स्वागत आहे', 'name_input': 'सुरू करण्यासाठी तुमचे नाव प्रविष्ट करा:',
        'upload': 'तुमची फॅक्टरी CSV अपलोड करा',
        'sample': '📋 नमुना फॅक्टरी डेटा वापरला जात आहे!',
        'kpi': '📊 मुख्य कामगिरी निर्देशक',
        'risk': '🚨 मशीन जोखीम इशारे',
        'charts': '📈 दृश्य विश्लेषण',
        'ai_section': '💬 तुमच्या मशीनांबद्दल AI ला विचारा',
        'report_title': '📝 AI देखभाल अहवाल',
        'report_btn': 'पूर्ण अहवाल तयार करा 📋',
        'ask_btn': 'AI ला विचारा 🤖', 'thinking': 'AI विचार करत आहे...',
        'generating': 'अहवाल तयार होत आहे...',
        'history': '📜 चॅट इतिहास',
        'voice_btn': '🎤 तुमचा प्रश्न बोला',
        'listening': '🎤 ऐकत आहे... आता बोला!',
        'heard': 'ऐकले', 'no_speech': 'आवाज आढळला नाही!',
        'type_question': 'किंवा तुमचा प्रश्न टाइप करा:',
        'chat_title': '💬 AI बॉटशी बोला',
        'chat_hello': '👋 नमस्कार! काहीही विचारा!',
        'chat_placeholder': 'प्रश्न टाइप करा...',
        'chat_send': 'पाठवा ➤', 'chat_clear': 'साफ करा 🗑️',
        'lang_label': '🌍 भाषा निवडा',
        'no_delay': '✅ सर्व मशीन सामान्यपणे कार्यरत आहेत!',
        'sidebar_desc': 'AI-चालित भविष्यसूचक देखभाल व्यासपीठ',
        'suggestions': [
            'कोणत्या मशीनांना तातडीने देखभाल हवी?',
            'उच्च अपयश जोखमीचे कारण काय?',
            'कोणता मशीन प्रकार सर्वाधिक अपयशी होतो?',
            'कोणत्या देखभाल उपाय सुचवता?'
        ],
        'report_prompt': 'मराठीत व्यावसायिक देखभाल अहवाल लिहा.',
        'ml_training': '🤖 ML मॉडेल प्रशिक्षण देत आहे...',
        'ml_ready': '✅ Random Forest मॉडेल तयार!',
        'tab1': '🔮 अपयश संभाव्यता', 'tab2': '🌡️ तापमान vs कंपन',
        'tab3': '💚 आरोग्य वितरण', 'tab4': '⏱️ रनटाइम विश्लेषण',
        'tab5': '🏭 मशीन प्रकार जोखीम',
    },
    'ଓଡ଼ିଆ': {
        'code': 'or-IN', 'welcome': 'ସ୍ୱାଗତ', 'name_input': 'ଆରମ୍ଭ କରିବାକୁ ଆପଣଙ୍କ ନାମ ଦିଅନ୍ତୁ:',
        'upload': 'ଆପଣଙ୍କ ଫ୍ୟାକ୍ଟରି CSV ଅପଲୋଡ୍ କରନ୍ତୁ',
        'sample': '📋 ନମୁନା ଫ୍ୟାକ୍ଟରି ଡାଟା ବ୍ୟବହୃତ ହଉଛି!',
        'kpi': '📊 ମୁଖ୍ୟ କାର୍ଯ୍ୟଦକ୍ଷତା ସୂଚକ', 'risk': '🚨 ମେସିନ ବିପଦ ସତର୍କତା',
        'charts': '📈 ଦୃଶ୍ୟ ବିଶ୍ଲେଷଣ', 'ai_section': '💬 AI କୁ ପଚାରନ୍ତୁ',
        'report_title': '📝 AI ରଖଣା ରିପୋର୍ଟ', 'report_btn': 'ସଂପୂର୍ଣ ରିପୋର୍ଟ ତିଆରି ✅',
        'ask_btn': 'AI ପଚାର 🤖', 'thinking': 'AI ଭାବୁଛି...',
        'generating': 'ରିପୋର୍ଟ ତିଆରି ହଉଛି...', 'history': '📜 ଚ୍ୟାଟ୍ ଇତିହାସ',
        'voice_btn': '🎤 ପ୍ରଶ୍ନ କୁହନ୍ତୁ', 'listening': '🎤 ଶୁଣୁଛି...',
        'heard': 'ଶୁଣିଲି', 'no_speech': 'ଶବ୍ଦ ମିଳିଲା ନାହିଁ!',
        'type_question': 'ପ୍ରଶ୍ନ ଟାଇପ୍ କରନ୍ତୁ:', 'chat_title': '💬 AI ବଟ',
        'chat_hello': '👋 ନମସ୍କାର!', 'chat_placeholder': 'ପ୍ରଶ୍ନ ଟାଇପ୍...',
        'chat_send': 'ପଠାନ୍ତୁ ➤', 'chat_clear': 'ସଫା 🗑️', 'lang_label': '🌍 ଭାଷା',
        'no_delay': '✅ ସବୁ ମେସିନ ସ୍ୱାଭାବିକ!', 'sidebar_desc': 'AI ରଖଣା ପ୍ଲାଟଫର୍ମ',
        'suggestions': ['କେଉଁ ମେସିନ ଅଧିକ ବିପଦ?', 'ମୋଟ ସ୍ୱାସ୍ଥ୍ୟ?', 'ସର୍ବୋଚ୍ଚ ତାପ?', 'ସୁପାରିଶ?'],
        'report_prompt': 'ଓଡ଼ିଆରେ ରଖଣା ରିପୋର୍ଟ ଲିଖନ୍ତୁ।',
        'ml_training': '🤖 ML ତାଲିମ...', 'ml_ready': '✅ ମଡେଲ ପ୍ରସ୍ତୁତ!',
        'tab1': '🔮 ବିଫଳତା', 'tab2': '🌡️ ତାପ vs କମ୍ପନ',
        'tab3': '💚 ସ୍ୱାସ୍ଥ୍ୟ', 'tab4': '⏱️ ରନଟାଇମ', 'tab5': '🏭 ମେସିନ ବିପଦ',
    },
    'অসমীয়া': {
        'code': 'as-IN', 'welcome': 'স্বাগতম', 'name_input': 'আৰম্ভ কৰিবলৈ আপোনাৰ নাম দিয়ক:',
        'upload': 'আপোনাৰ কাৰখানা CSV আপলোড কৰক',
        'sample': '📋 নমুনা কাৰখানা ডেটা ব্যৱহাৰ হৈছে!',
        'kpi': '📊 মুখ্য কাৰ্যক্ষমতা সূচক', 'risk': '🚨 মেচিন বিপদ সতৰ্কবাৰ্তা',
        'charts': '📈 দৃশ্য বিশ্লেষণ', 'ai_section': '💬 AI ক সোধক',
        'report_title': '📝 AI ৰক্ষণাবেক্ষণ প্ৰতিবেদন', 'report_btn': 'সম্পূৰ্ণ প্ৰতিবেদন 📋',
        'ask_btn': 'AI সোধক 🤖', 'thinking': 'AI ভাবিছে...',
        'generating': 'প্ৰতিবেদন তৈয়াৰ...', 'history': '📜 চেট ইতিহাস',
        'voice_btn': '🎤 প্ৰশ্ন কওক', 'listening': '🎤 শুনিছো...',
        'heard': 'শুনিলো', 'no_speech': 'শব্দ পোৱা নগল!',
        'type_question': 'প্ৰশ্ন টাইপ কৰক:', 'chat_title': '💬 AI বট',
        'chat_hello': '👋 নমস্কাৰ!', 'chat_placeholder': 'প্ৰশ্ন টাইপ...',
        'chat_send': 'পঠাওক ➤', 'chat_clear': 'পৰিষ্কাৰ 🗑️', 'lang_label': '🌍 ভাষা',
        'no_delay': '✅ সকলো মেচিন স্বাভাৱিক!', 'sidebar_desc': 'AI ৰক্ষণাবেক্ষণ প্লেটফৰ্ম',
        'suggestions': ['কোন মেচিনত অধিক বিপদ?', 'গড় স্বাস্থ্য?', 'সৰ্বোচ্চ তাপ?', 'পৰামৰ্শ?'],
        'report_prompt': 'অসমীয়াত ৰক্ষণাবেক্ষণ প্ৰতিবেদন লিখক।',
        'ml_training': '🤖 ML প্ৰশিক্ষণ...', 'ml_ready': '✅ মডেল সাজু!',
        'tab1': '🔮 বিফলতা', 'tab2': '🌡️ তাপ vs কম্পন',
        'tab3': '💚 স্বাস্থ্য', 'tab4': '⏱️ ৰানটাইম', 'tab5': '🏭 মেচিন বিপদ',
    },
    'संस्कृतम्': {
        'code': 'sa-IN', 'welcome': 'स्वागतम्', 'name_input': 'स्वनाम लिखतु:',
        'upload': 'CSV संस्थापयतु', 'sample': '📋 आदर्श सामग्री!',
        'kpi': '📊 प्रदर्शन सूचकाः', 'risk': '🚨 यन्त्र जोखिम',
        'charts': '📈 विश्लेषणम्', 'ai_section': '💬 AI पृच्छतु',
        'report_title': '📝 प्रतिवेदनम्', 'report_btn': 'AI प्रतिवेदनं 📋',
        'ask_btn': 'AI पृच्छतु 🤖', 'thinking': 'AI चिन्तयति...',
        'generating': 'रच्यते...', 'history': '📜 संवाद',
        'voice_btn': '🎤 वदतु', 'listening': '🎤 शृणोति...',
        'heard': 'श्रुतम्', 'no_speech': 'न श्रुता!',
        'type_question': 'लिखतु:', 'chat_title': '💬 AI संवादः',
        'chat_hello': '👋 नमस्ते!', 'chat_placeholder': 'लिखतु...',
        'chat_send': 'प्रेषयतु ➤', 'chat_clear': 'शोधयतु 🗑️', 'lang_label': '🌍 भाषा',
        'no_delay': '✅ सर्वाणि यन्त्राणि सामान्यानि!', 'sidebar_desc': 'AI यन्त्र विश्लेषणम्',
        'suggestions': ['कस्य यन्त्रस्य जोखिम?', 'औसत स्वास्थ्यम्?', 'सर्वोच्च ताप?', 'अनुशंसा?'],
        'report_prompt': 'संस्कृते यन्त्र प्रतिवेदनं लिखतु।',
        'ml_training': '🤖 ML तालीम...', 'ml_ready': '✅ मॉडल सिद्धम्!',
        'tab1': '🔮 विफलता', 'tab2': '🌡️ ताप vs कम्पन',
        'tab3': '💚 स्वास्थ्य', 'tab4': '⏱️ रनटाइम', 'tab5': '🏭 यन्त्र जोखिम',
    },
    'Konkani': {
        'code': 'kok-IN', 'welcome': 'स्वागत', 'name_input': 'नांव घालात:',
        'upload': 'CSV अपलोड करात', 'sample': '📋 नमुनो डेटा!',
        'kpi': '📊 कामगिरी सूचक', 'risk': '🚨 मशीन जोखीम',
        'charts': '📈 विश्लेषण', 'ai_section': '💬 AI विचारात',
        'report_title': '📝 AI अहवाल', 'report_btn': 'अहवाल 📋',
        'ask_btn': 'AI विचारात 🤖', 'thinking': 'AI विचार करता...',
        'generating': 'तयार जाता...', 'history': '📜 इतिहास',
        'voice_btn': '🎤 सांगात', 'listening': '🎤 आयकतां...',
        'heard': 'आयकलें', 'no_speech': 'आवाज ना!',
        'type_question': 'टायप करात:', 'chat_title': '💬 AI बोट',
        'chat_hello': '👋 देव बरें करूं!', 'chat_placeholder': 'टायप...',
        'chat_send': 'धाडात ➤', 'chat_clear': 'साफ 🗑️', 'lang_label': '🌍 भास',
        'no_delay': '✅ सगळ्यो मशीनी सामान्य!', 'sidebar_desc': 'AI मशीन विश्लेषण',
        'suggestions': ['कोणाक चड जोखीम?', 'सरासरी आरोग्य?', 'सर्वात चड ताप?', 'उपाय?'],
        'report_prompt': 'कोंकणींत अहवाल लिखात।',
        'ml_training': '🤖 ML तालीम...', 'ml_ready': '✅ मॉडल तयार!',
        'tab1': '🔮 अपयश', 'tab2': '🌡️ ताप vs कंपन',
        'tab3': '💚 आरोग्य', 'tab4': '⏱️ रनटाइम', 'tab5': '🏭 मशीन जोखीम',
    },
    'Manipuri': {
        'code': 'mni-IN', 'welcome': 'Yaiskang', 'name_input': 'Mina pi:',
        'upload': 'Factory CSV upload tou', 'sample': '📋 Sample data!',
        'kpi': '📊 KPIs', 'risk': '🚨 Machine Risk',
        'charts': '📈 Analytics', 'ai_section': '💬 AI da dong',
        'report_title': '📝 AI Report', 'report_btn': 'Report 📋',
        'ask_btn': 'AI dong 🤖', 'thinking': 'AI chanba...',
        'generating': 'Report touri...', 'history': '📜 Chat History',
        'voice_btn': '🎤 Haibak', 'listening': '🎤 Chatte...',
        'heard': 'Chatkhre', 'no_speech': 'Speech mateng!',
        'type_question': 'Question type tou:', 'chat_title': '💬 AI Bot',
        'chat_hello': '👋 Khurumjari!', 'chat_placeholder': 'Type...',
        'chat_send': 'Thong ➤', 'chat_clear': 'Saf 🗑️', 'lang_label': '🌍 Language',
        'no_delay': '✅ All machines normal!', 'sidebar_desc': 'AI Predictive Maintenance',
        'suggestions': ['High risk machines?', 'Avg health?', 'Top temperature?', 'Recommendations?'],
        'report_prompt': 'Write maintenance report in Manipuri.',
        'ml_training': '🤖 ML training...', 'ml_ready': '✅ Model ready!',
        'tab1': '🔮 Failure', 'tab2': '🌡️ Temp vs Vibration',
        'tab3': '💚 Health', 'tab4': '⏱️ Runtime', 'tab5': '🏭 Machine Risk',
    },
    'Bodo': {
        'code': 'brx-IN', 'welcome': 'Swargiyari', 'name_input': 'Nwngni ming de:',
        'upload': 'Factory CSV upload hou', 'sample': '📋 Sample data!',
        'kpi': '📊 KPIs', 'risk': '🚨 Machine Risk',
        'charts': '📈 Analytics', 'ai_section': '💬 AI da phang',
        'report_title': '📝 AI Report', 'report_btn': 'Report 📋',
        'ask_btn': 'AI phang 🤖', 'thinking': 'AI donfwr...',
        'generating': 'Report houfwr...', 'history': '📜 Chat History',
        'voice_btn': '🎤 Ha', 'listening': '🎤 Abol...',
        'heard': 'Abolfwr', 'no_speech': 'Speech nei!',
        'type_question': 'Question type hou:', 'chat_title': '💬 AI Bot',
        'chat_hello': '👋 Bwisagi!', 'chat_placeholder': 'Type...',
        'chat_send': 'Thang ➤', 'chat_clear': 'Saf 🗑️', 'lang_label': '🌍 Language',
        'no_delay': '✅ All machines normal!', 'sidebar_desc': 'AI Predictive Maintenance',
        'suggestions': ['High risk machines?', 'Avg health?', 'Top temp?', 'Recommendations?'],
        'report_prompt': 'Write maintenance report in Bodo.',
        'ml_training': '🤖 ML training...', 'ml_ready': '✅ Model ready!',
        'tab1': '🔮 Failure', 'tab2': '🌡️ Temp vs Vibration',
        'tab3': '💚 Health', 'tab4': '⏱️ Runtime', 'tab5': '🏭 Machine Risk',
    },
}

# ══════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════
st.set_page_config(page_title='AutoAnalyst — Predictive Maintenance', page_icon='⚙️', layout='wide')

lang = st.sidebar.selectbox('🌍 Select Language', list(LANGUAGES.keys()))
txt  = LANGUAGES[lang]

st.sidebar.markdown(f"""
<div style='text-align:center; padding:10px 0;'>
    <span style='font-size:2.5rem;'>⚙️</span><br>
    <span style='font-size:1.3rem; font-weight:700; color:#F97316;'>AutoAnalyst</span><br>
    <span style='font-size:0.75rem; color:#aaa;'>{txt['sidebar_desc']}</span>
</div>
""", unsafe_allow_html=True)
st.sidebar.markdown("---")

with st.sidebar.expander(txt['chat_title'], expanded=False):
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = [{'role': 'bot', 'msg': txt['chat_hello']}]
    for chat in st.session_state.chat_history:
        prefix = "🤖" if chat['role'] == 'bot' else "👤"
        st.markdown(f"{prefix} {chat['msg']}")
    popup_q = st.text_input(txt['chat_placeholder'], key='popup_input', label_visibility='collapsed')
    c1, c2  = st.columns(2)
    with c1:
        if st.button(txt['chat_send'], key='popup_send') and popup_q:
            st.session_state.chat_history.append({'role': 'user', 'msg': popup_q})
            ctx    = st.session_state.get('df_summary', 'No data loaded.')
            answer = ask_groq_fn(
                f"You are an expert predictive maintenance engineer.\n"
                f"Data:\n{ctx}\nAnswer in {lang}: {popup_q}"
            )
            st.session_state.chat_history.append({'role': 'bot', 'msg': answer})
            st.rerun()
    with c2:
        if st.button(txt['chat_clear'], key='popup_clear'):
            st.session_state.chat_history = [{'role': 'bot', 'msg': txt['chat_hello']}]
            st.rerun()

# ══════════════════════════════════════════════════════════════
# HERO HEADER
# ══════════════════════════════════════════════════════════════
st.markdown("""
<div style='background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #1a0a00 100%);
            padding:2rem 2.5rem; border-radius:16px; margin-bottom:1.5rem;'>
    <div style='display:flex; align-items:center; gap:1rem;'>
        <span style='font-size:3rem;'>⚙️</span>
        <div>
            <h1 style='color:#F97316; margin:0; font-size:2.2rem; font-weight:800;'>AutoAnalyst</h1>
            <p style='color:#fed7aa; margin:4px 0 0 0; font-size:1rem;'>AI-Powered Predictive Maintenance Platform</p>
            <p style='color:#888; margin:2px 0 0 0; font-size:0.82rem;'>Upload machine sensor data → Train ML model → Detect failures → Prevent downtime</p>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# ROLE-BASED LOGIN
# ══════════════════════════════════════════════════════════════
if 'auth_role' not in st.session_state:
    st.session_state.auth_role = None
    st.session_state.auth_name = None

if not st.session_state.auth_role:
    st.markdown("### \U0001f510 Login to AutoAnalyst")
    lc1, lc2, lc3 = st.columns([1,2,1])
    with lc2:
        login_user = st.text_input("Username", placeholder="admin / manager / operator")
        login_pass = st.text_input("Password", type="password", placeholder="password")
        if st.button("\U0001f511 Login", type="primary", use_container_width=True):
            users = get_users()
            hashed = hashlib.md5(login_pass.encode()).hexdigest()
            if login_user in users and users[login_user]['password'] == hashed:
                st.session_state.auth_role = users[login_user]['role']
                st.session_state.auth_name = users[login_user]['name']
                st.rerun()
            else:
                st.error("Invalid username or password.")
        st.caption("Demo accounts: admin/admin123 | manager/manager123 | operator/op123")
    st.stop()

role_info = ROLES[current_role()]
role_color = role_info["color"]
role_emoji = role_info["emoji"]
role_label = role_info["label"]
st.sidebar.markdown(
    f"<div style='background:#1a1a2e;padding:8px 12px;border-radius:8px;margin-bottom:8px;"
    f"border-left:3px solid {role_color};'>"
    f"{role_emoji} <b>{current_user_name()}</b><br>"
    f"<span style='font-size:0.75rem;color:#aaa;'>Role: {role_label}</span></div>",
    unsafe_allow_html=True
)
if st.sidebar.button("\U0001f6aa Logout"):
    st.session_state.auth_role = None
    st.session_state.auth_name = None
    st.rerun()

name = current_user_name()
st.success(f"{txt['welcome']}, {name}! {role_info['emoji']} ({role_info['label']})")

# ══════════════════════════════════════════════════════════════
# CSV UPLOAD
# ══════════════════════════════════════════════════════════════
st.markdown(f"### 📂 {txt['upload']}")
uploaded = st.file_uploader(txt['upload'], type='csv',
    help="Best columns: Machine_ID, Machine_Type, Temperature_C, Vibration_mms, Pressure_bar, RPM, Current_A, Oil_Level_pct, Runtime_Hours, Health_Score, Failure")

if uploaded:
    df = pd.read_csv(uploaded)
    st.success(f"✅ Loaded **{len(df)} records** | **{len(df.columns)} columns detected**")
else:
    sample_path = 'factory_sensor_data.csv'
    if os.path.exists(sample_path):
        df = pd.read_csv(sample_path)
        st.info(txt['sample'])
    else:
        st.error("No data found. Please upload a CSV file.")
        st.stop()

# ══════════════════════════════════════════════════════════════
# SMART COLUMN MAPPER
# ══════════════════════════════════════════════════════════════
REQUIRED_COLS = {
    "Temperature_C": "🌡️ Temperature", "Vibration_mms": "📳 Vibration",
    "Pressure_bar": "💨 Pressure", "RPM": "⚙️ RPM / Speed",
    "Current_A": "⚡ Current / Power", "Oil_Level_pct": "🛢️ Oil / Fluid Level",
    "Runtime_Hours": "⏱️ Runtime / Operating Hours", "Health_Score": "💚 Health / Condition Score",
    "Failure": "🚨 Failure / Target (0 or 1)", "Machine_ID": "🏭 Machine ID",
    "Machine_Type": "🔧 Machine Type",
}
missing_cols = [c for c in REQUIRED_COLS if c not in df.columns]

if uploaded and missing_cols:
    st.warning(f"⚠️ **{len(missing_cols)} columns need mapping** — Your CSV has different column names. Let's fix that!")
    with st.expander("🔧 Column Mapper — Map Your CSV Columns", expanded=True):
        st.markdown("**Map your CSV columns to the app's expected columns:**")
        st.markdown("*(Select 'Skip' if your CSV doesn't have that data)*")
        csv_cols = ["-- Skip --"] + list(df.columns)
        mapping  = {}
        col1, col2 = st.columns(2)
        for i, (app_col, label) in enumerate(REQUIRED_COLS.items()):
            if app_col in df.columns:
                mapping[app_col] = app_col
                continue
            auto_match = "-- Skip --"
            lower_cols = [c.lower() for c in df.columns]
            hints = {
                "Temperature_C": ["temp","temperature","air_temp","process_temp"],
                "Vibration_mms": ["vibrat","vib","noise"],
                "Pressure_bar":  ["pressure","torque","force"],
                "RPM":           ["rpm","speed","rotation","rotational"],
                "Current_A":     ["current","power","amp","watt"],
                "Oil_Level_pct": ["oil","fluid","lubri"],
                "Runtime_Hours": ["runtime","hours","wear","age","tool_wear"],
                "Health_Score":  ["health","condition","score","quality"],
                "Failure":       ["fail","target","label","breakdown","error"],
                "Machine_ID":    ["id","machine","uid","unit"],
                "Machine_Type":  ["type","category","kind","variant"],
            }
            for hint in hints.get(app_col, []):
                for j, lc in enumerate(lower_cols):
                    if hint in lc:
                        auto_match = df.columns[j]
                        break
                if auto_match != "-- Skip --":
                    break
            target_col = col1 if i % 2 == 0 else col2
            with target_col:
                selected = st.selectbox(label, csv_cols,
                    index=csv_cols.index(auto_match) if auto_match in csv_cols else 0,
                    key=f"map_{app_col}")
                if selected != "-- Skip --":
                    mapping[app_col] = selected

        if st.button("✅ Apply Column Mapping", type="primary"):
            reverse_map = {v: k for k, v in mapping.items() if v != k}
            df = df.rename(columns=reverse_map)
            if "Temperature_C" in df.columns and df["Temperature_C"].mean() > 200:
                df["Temperature_C"] = (df["Temperature_C"] - 273.15).round(1)
                st.info("🌡️ Temperature converted from Kelvin to Celsius automatically!")
            if "Vibration_mms"  not in df.columns: df["Vibration_mms"]  = 0.5
            if "Current_A"      not in df.columns: df["Current_A"]       = 12.0
            if "Oil_Level_pct"  not in df.columns: df["Oil_Level_pct"]   = 75.0
            if "Health_Score"   not in df.columns:
                df["Health_Score"] = (100 - df["Failure"] * 50).clip(0,100) if "Failure" in df.columns else 80.0
            if "Maintenance_Due" not in df.columns: df["Maintenance_Due"] = df.get("Failure", 0)
            if "Location"       not in df.columns: df["Location"]        = "Plant-A"
            if "Machine_Type"   not in df.columns: df["Machine_Type"]    = "Machine"
            if "Machine_ID"     not in df.columns: df["Machine_ID"]      = [f"M{str(i).zfill(3)}" for i in range(1, len(df)+1)]
            st.session_state['mapped_df'] = df
            st.success("✅ Columns mapped successfully! Scroll down to see results.")
            st.rerun()

    if 'mapped_df' in st.session_state:
        df = st.session_state['mapped_df']
elif not uploaded:
    if 'mapped_df' in st.session_state:
        del st.session_state['mapped_df']
else:
    if 'mapped_df' in st.session_state:
        del st.session_state['mapped_df']
    st.success("✅ All columns detected automatically — no mapping needed!")

with st.expander("📄 Raw Data Preview", expanded=False):
    st.dataframe(df, use_container_width=True)

# ══════════════════════════════════════════════════════════════
# ML MODEL
# ══════════════════════════════════════════════════════════════
model_data  = None
has_ml      = False
ml_accuracy = None
saved_model = load_saved_model()

if saved_model:
    df, has_ml  = run_prediction(df, saved_model)
    ml_accuracy = saved_model.get('accuracy', None)
    st.sidebar.success("✅ ML Model loaded! (Pre-trained)")
elif 'Failure' in df.columns and ML_AVAILABLE:
    with st.spinner(txt['ml_training']):
        trained, err = train_on_data(df)
    if trained:
        df, has_ml  = run_prediction(df, trained)
        ml_accuracy = trained['accuracy']
        st.sidebar.success(f"{txt['ml_ready']} Accuracy: {ml_accuracy}%")
    else:
        st.sidebar.warning(f"ML skipped: {err}")
else:
    st.sidebar.info("💡 Add a 'Failure' column (0/1) to enable ML training.")

summary_cols = [c for c in ['Machine_ID','Temperature_C','Vibration_mms','Runtime_Hours',
                              'Health_Score','Failure_Probability_pct','Risk_Level'] if c in df.columns]
st.session_state.df_summary = df[summary_cols].head(30).to_string() if summary_cols else df.head(20).to_string()

# ══════════════════════════════════════════════════════════════
# KPI DASHBOARD
# ══════════════════════════════════════════════════════════════
st.markdown(f"### {txt['kpi']}")
total_machines = df['Machine_ID'].nunique() if 'Machine_ID' in df.columns else len(df)
avg_temp       = round(df['Temperature_C'].mean(), 1) if 'Temperature_C' in df.columns else 'N/A'
avg_runtime    = round(df['Runtime_Hours'].mean(), 0) if 'Runtime_Hours' in df.columns else 'N/A'
avg_health     = round(df.groupby('Machine_ID')['Health_Score'].mean().mean(), 1) if ('Health_Score' in df.columns and 'Machine_ID' in df.columns) else (round(df['Health_Score'].mean(), 1) if 'Health_Score' in df.columns else 'N/A')

if has_ml:
    high_risk = df[df['Risk_Level']=='HIGH']['Machine_ID'].nunique() if 'Machine_ID' in df.columns else len(df[df['Risk_Level']=='HIGH'])
    med_risk  = df[df['Risk_Level']=='MEDIUM']['Machine_ID'].nunique() if 'Machine_ID' in df.columns else len(df[df['Risk_Level']=='MEDIUM'])
    k1,k2,k3,k4,k5,k6 = st.columns(6)
    k1.metric("🏭 Machines", total_machines)
    k2.metric("🔴 HIGH Risk", high_risk, delta=f"{high_risk} critical", delta_color="inverse")
    k3.metric("🟡 MEDIUM Risk", med_risk)
    k4.metric("💚 Avg Health", f"{avg_health}%" if avg_health != 'N/A' else 'N/A')
    k5.metric("🌡️ Avg Temp", f"{avg_temp}°C")
    k6.metric("🤖 ML Accuracy", f"{ml_accuracy}%" if ml_accuracy else "N/A")
else:
    k1,k2,k3,k4 = st.columns(4)
    k1.metric("🏭 Machines", total_machines)
    k2.metric("🌡️ Avg Temp", f"{avg_temp}°C")
    k3.metric("⏱️ Avg Runtime", f"{avg_runtime} hrs")
    k4.metric("💚 Avg Health", f"{avg_health}%" if avg_health != 'N/A' else 'N/A')

# ══════════════════════════════════════════════════════════════
# RISK ALERTS  (with ★ COST ESTIMATOR integrated)
# ══════════════════════════════════════════════════════════════
st.markdown(f"### {txt['risk']}")
if has_ml:
    high_df = df[df['Risk_Level']=='HIGH'].sort_values('Failure_Probability_pct', ascending=False)
    if 'Machine_ID' in high_df.columns:
        high_df = high_df.drop_duplicates(subset='Machine_ID', keep='first').reset_index(drop=True)
    med_df = df[df['Risk_Level']=='MEDIUM']
    if 'Machine_ID' in med_df.columns:
        med_df = med_df.drop_duplicates(subset='Machine_ID', keep='first').reset_index(drop=True)
    low_cnt = total_machines - high_risk - len(med_df)

    if len(high_df) > 0:
        st.error(f"⚠️ **{len(high_df)} machine(s) at HIGH risk of failure!**")

        # ★ COST ESTIMATOR — fleet-level summary
        total_repair_cost = 0
        total_downtime_cost = 0
        for _, row in high_df.iterrows():
            mtype = row.get('Machine_Type', 'Machine')
            fp    = row.get('Failure_Probability_pct', 80)
            r, _, d = get_cost_estimate(mtype, fp)
            total_repair_cost   += r
            total_downtime_cost += d
        ce1, ce2, ce3 = st.columns(3)
        ce1.metric("💰 Est. Repair Cost (HIGH risk fleet)", f"₹{total_repair_cost:,.0f}")
        ce2.metric("⏱️ Est. Downtime Cost", f"₹{total_downtime_cost:,.0f}")
        ce3.metric("🔥 Total Cost of Inaction", f"₹{(total_repair_cost + total_downtime_cost):,.0f}")

        with st.expander(f"🔴 View all {len(high_df)} HIGH-risk machines (with cost estimates)", expanded=True):
            for _, row in high_df.iterrows():
                reasons = []
                if row.get('Temperature_C', 0) > 90:   reasons.append(f"🌡️ Temp={row['Temperature_C']}°C")
                if row.get('Vibration_mms', 0) > 1.0:  reasons.append(f"📳 Vibration={row['Vibration_mms']}")
                if row.get('Runtime_Hours', 0) > 7000: reasons.append(f"⏱️ Runtime={row['Runtime_Hours']}h")
                if row.get('Oil_Level_pct', 100) < 30: reasons.append(f"🛢️ Oil={row['Oil_Level_pct']}%")
                if row.get('Health_Score', 100) < 40:  reasons.append(f"💔 Health={row['Health_Score']}%")
                reason_str = " | ".join(reasons) if reasons else "Multiple sensor anomalies"

                mtype = row.get('Machine_Type', 'Machine')
                fp    = row.get('Failure_Probability_pct', 80)
                est_repair, est_replace, est_downtime = get_cost_estimate(mtype, fp)

                with st.container():
                    st.error(
                        f"🔴 **{row.get('Machine_ID','Unknown')}** ({mtype}) — "
                        f"Failure Probability: **{fp}%** | {reason_str}"
                    )
                    cc1, cc2, cc3 = st.columns(3)
                    cc1.markdown(f"💰 **Est. Repair:** ₹{est_repair:,}")
                    cc2.markdown(f"🔄 **Replacement:** ₹{est_replace:,}")
                    cc3.markdown(f"⏱️ **Downtime Cost:** ₹{est_downtime:,}")
                    st.markdown("---")

        st.download_button("⬇️ Download HIGH Risk Machines CSV",
            data=high_df.to_csv(index=False).encode('utf-8'),
            file_name="high_risk_machines.csv", mime="text/csv")
        if len(med_df) > 0:
            st.warning(f"🟡 **{len(med_df)} machine(s) at MEDIUM risk** — schedule inspection soon.")
    else:
        st.success(txt['no_delay'])
    st.info(f"🟢 **{low_cnt} machines at LOW risk** — operating normally.")
else:
    alerts = []
    if 'Temperature_C' in df.columns:
        for _, r in df[df['Temperature_C'] > 90].iterrows():
            alerts.append(f"🌡️ **{r.get('Machine_ID','?')}** — Temperature critical: {r['Temperature_C']}°C")
    if 'Vibration_mms' in df.columns:
        for _, r in df[df['Vibration_mms'] > 1.0].iterrows():
            alerts.append(f"📳 **{r.get('Machine_ID','?')}** — Vibration high: {r['Vibration_mms']} mm/s")
    if 'Oil_Level_pct' in df.columns:
        for _, r in df[df['Oil_Level_pct'] < 30].iterrows():
            alerts.append(f"🛢️ **{r.get('Machine_ID','?')}** — Oil level low: {r['Oil_Level_pct']}%")
    if alerts:
        st.error(f"⚠️ **{len(alerts)} alert(s) detected (rule-based):**")
        for a in alerts[:20]: st.error(a)
    else:
        st.success(txt['no_delay'])

# ══════════════════════════════════════════════════════════════
# ★ NEW FEATURE 3: CUSTOM ALERT THRESHOLDS
# ══════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("### ⚙️ Custom Alert Thresholds")
with st.expander("🔧 Configure Warning & Critical Thresholds per Sensor", expanded=False):
    st.markdown("Set your own sensor thresholds. Machines crossing these will be flagged independently of the ML model.")
    th_col1, th_col2, th_col3 = st.columns(3)

    with th_col1:
        st.markdown("**🌡️ Temperature (°C)**")
        temp_warn  = st.slider("Warning above", 60, 120, 85, key='th_temp_warn')
        temp_crit  = st.slider("Critical above", 70, 150, 100, key='th_temp_crit')

    with th_col2:
        st.markdown("**📳 Vibration (mm/s)**")
        vib_warn   = st.slider("Warning above", 0.3, 2.0, 0.8, step=0.05, key='th_vib_warn')
        vib_crit   = st.slider("Critical above", 0.5, 3.0, 1.2, step=0.05, key='th_vib_crit')

    with th_col3:
        st.markdown("**🛢️ Oil Level (%)**")
        oil_warn   = st.slider("Warning below", 10, 60, 40, key='th_oil_warn')
        oil_crit   = st.slider("Critical below", 5,  40, 20, key='th_oil_crit')

    rt_col1, rt_col2 = st.columns(2)
    with rt_col1:
        st.markdown("**⏱️ Runtime (Hours)**")
        rt_warn = st.slider("Warning above", 2000, 12000, 6000, step=500, key='th_rt_warn')
        rt_crit = st.slider("Critical above", 3000, 15000, 9000, step=500, key='th_rt_crit')
    with rt_col2:
        st.markdown("**💚 Health Score (%)**")
        hs_warn = st.slider("Warning below", 20, 70, 50, key='th_hs_warn')
        hs_crit = st.slider("Critical below", 10, 50, 30, key='th_hs_crit')

    if st.button("🔍 Run Custom Threshold Check", type="primary"):
        custom_alerts = []
        for _, row in df.drop_duplicates(subset='Machine_ID').iterrows() if 'Machine_ID' in df.columns else df.iterrows():
            mid   = row.get('Machine_ID', '?')
            mtype = row.get('Machine_Type', '')
            flags = []
            if 'Temperature_C'  in df.columns:
                t = row.get('Temperature_C', 0)
                if t > temp_crit:  flags.append(('🔴', f"Temp={t}°C > critical {temp_crit}°C"))
                elif t > temp_warn: flags.append(('🟡', f"Temp={t}°C > warning {temp_warn}°C"))
            if 'Vibration_mms'  in df.columns:
                v = row.get('Vibration_mms', 0)
                if v > vib_crit:   flags.append(('🔴', f"Vibration={v} > critical {vib_crit}"))
                elif v > vib_warn:  flags.append(('🟡', f"Vibration={v} > warning {vib_warn}"))
            if 'Oil_Level_pct'  in df.columns:
                o = row.get('Oil_Level_pct', 100)
                if o < oil_crit:   flags.append(('🔴', f"Oil={o}% < critical {oil_crit}%"))
                elif o < oil_warn:  flags.append(('🟡', f"Oil={o}% < warning {oil_warn}%"))
            if 'Runtime_Hours'  in df.columns:
                r = row.get('Runtime_Hours', 0)
                if r > rt_crit:    flags.append(('🔴', f"Runtime={r}h > critical {rt_crit}h"))
                elif r > rt_warn:   flags.append(('🟡', f"Runtime={r}h > warning {rt_warn}h"))
            if 'Health_Score'   in df.columns:
                h = row.get('Health_Score', 100)
                if h < hs_crit:    flags.append(('🔴', f"Health={h}% < critical {hs_crit}%"))
                elif h < hs_warn:   flags.append(('🟡', f"Health={h}% < warning {hs_warn}%"))
            if flags:
                custom_alerts.append((mid, mtype, flags))

        if custom_alerts:
            st.warning(f"⚠️ **{len(custom_alerts)} machine(s) flagged by custom thresholds:**")
            for mid, mtype, flags in custom_alerts[:30]:
                crits = [f[1] for f in flags if f[0]=='🔴']
                warns = [f[1] for f in flags if f[0]=='🟡']
                if crits:
                    st.error(f"🔴 **{mid}** ({mtype}) — {' | '.join(crits)}")
                if warns:
                    st.warning(f"🟡 **{mid}** ({mtype}) — {' | '.join(warns)}")
        else:
            st.success("✅ All machines are within your custom thresholds.")

# ══════════════════════════════════════════════════════════════
# VISUAL ANALYTICS
# ══════════════════════════════════════════════════════════════
st.markdown(f"### {txt['charts']}")
IS_FACTORY = all(c in df.columns for c in ['Temperature_C', 'Vibration_mms'])

if IS_FACTORY and has_ml:
    color_map = {'LOW': '#22c55e', 'MEDIUM': '#f59e0b', 'HIGH': '#ef4444'}
    tabs = st.tabs([txt['tab1'], txt['tab2'], txt['tab3'], txt['tab4'], txt['tab5']])
    with tabs[0]:
        top20 = df.nlargest(20, 'Failure_Probability_pct')
        fig = px.bar(top20, x='Machine_ID' if 'Machine_ID' in df.columns else top20.index,
                     y='Failure_Probability_pct', color='Risk_Level', color_discrete_map=color_map,
                     title='Top 20 Machines — Failure Probability (%)',
                     labels={'Failure_Probability_pct': 'Failure Probability (%)'})
        fig.add_hline(y=60, line_dash="dash", line_color="red",    annotation_text="HIGH threshold")
        fig.add_hline(y=30, line_dash="dash", line_color="orange", annotation_text="MEDIUM threshold")
        st.plotly_chart(fig, use_container_width=True)
    with tabs[1]:
        fig = px.scatter(df, x='Temperature_C', y='Vibration_mms', color='Risk_Level',
                         color_discrete_map=color_map, size='Failure_Probability_pct',
                         hover_data=['Machine_ID'] if 'Machine_ID' in df.columns else None,
                         title='Temperature vs Vibration (bubble = failure probability)')
        fig.add_vline(x=90,  line_dash="dash", line_color="red",    annotation_text="Temp danger zone")
        fig.add_hline(y=1.0, line_dash="dash", line_color="orange", annotation_text="Vibration limit")
        st.plotly_chart(fig, use_container_width=True)
    with tabs[2]:
        if 'Health_Score' in df.columns:
            fig = px.histogram(df, x='Health_Score', color='Risk_Level', color_discrete_map=color_map,
                               nbins=20, title='Machine Health Score Distribution')
            st.plotly_chart(fig, use_container_width=True)
    with tabs[3]:
        if 'Runtime_Hours' in df.columns:
            y_col = 'Health_Score' if 'Health_Score' in df.columns else 'Failure_Probability_pct'
            fig = px.scatter(df, x='Runtime_Hours', y=y_col, color='Risk_Level',
                             color_discrete_map=color_map,
                             hover_data=['Machine_ID'] if 'Machine_ID' in df.columns else None,
                             title='Runtime Hours vs Health Score')
            fig.add_vline(x=7000, line_dash="dash", line_color="red", annotation_text="High runtime warning")
            st.plotly_chart(fig, use_container_width=True)
    with tabs[4]:
        if 'Machine_Type' in df.columns:
            risk_type = df.groupby('Machine_Type')['Failure_Probability_pct'].mean().reset_index()
            risk_type.columns = ['Machine_Type', 'Avg_Failure_%']
            fig = px.bar(risk_type.sort_values('Avg_Failure_%', ascending=False),
                         x='Machine_Type', y='Avg_Failure_%',
                         color='Avg_Failure_%', color_continuous_scale='RdYlGn_r',
                         title='Avg Failure Probability by Machine Type (%)')
            st.plotly_chart(fig, use_container_width=True)
else:
    @st.cache_data(show_spinner=False)
    def get_chart_profile(cols_key, sample_key):
        prompt = f"""Analyse this CSV metadata and return ONLY valid JSON, no markdown.
Columns: {df.columns.tolist()}
First 3 rows: {df.head(3).to_string()}
Return:
{{"charts": [
  {{"title":"...", "type":"bar|line|pie|scatter|histogram", "x":"col", "y":"col_or_null", "color":"col_or_null"}},
  {{"title":"...", "type":"...", "x":"col", "y":"col_or_null", "color":"col_or_null"}},
  {{"title":"...", "type":"...", "x":"col", "y":"col_or_null", "color":"col_or_null"}}
]}}
Use ONLY columns that exist in: {df.columns.tolist()}"""
        raw = ask_groq_fn(prompt, 600)
        raw = raw.strip().lstrip("```json").lstrip("```").rstrip("```")
        try:
            return json.loads(raw)
        except:
            return {"charts": []}

    with st.spinner("🤖 AI generating charts..."):
        profile = get_chart_profile(str(df.columns.tolist()), df.head(3).to_string())
    charts = profile.get('charts', [])
    if charts:
        tabs = st.tabs([c.get('title', f'Chart {i+1}') for i, c in enumerate(charts)])
        for tab, chart in zip(tabs, charts):
            with tab:
                try:
                    ctype = chart.get('type','bar')
                    x_col = chart.get('x'); y_col = chart.get('y')
                    c_col = chart.get('color'); title = chart.get('title','')
                    x_ok = x_col and x_col in df.columns
                    y_ok = y_col and y_col in df.columns
                    c_ok = c_col and c_col in df.columns
                    if   ctype=='bar'       and x_ok and y_ok: fig = px.bar(df, x=x_col, y=y_col, color=c_col if c_ok else None, title=title)
                    elif ctype=='line'      and x_ok and y_ok: fig = px.line(df, x=x_col, y=y_col, color=c_col if c_ok else None, title=title)
                    elif ctype=='pie'       and x_ok and y_ok: fig = px.pie(df, names=x_col, values=y_col, title=title)
                    elif ctype=='scatter'   and x_ok and y_ok: fig = px.scatter(df, x=x_col, y=y_col, color=c_col if c_ok else None, title=title)
                    elif ctype=='histogram' and x_ok:           fig = px.histogram(df, x=x_col, color=c_col if c_ok else None, title=title)
                    elif x_ok:
                        vc = df[x_col].value_counts().reset_index(); vc.columns = [x_col,'Count']
                        fig = px.bar(vc, x=x_col, y='Count', title=title)
                    else:
                        st.info("Could not render chart."); continue
                    st.plotly_chart(fig, use_container_width=True)
                except Exception as e:
                    st.warning(f"Chart error: {e}")

# ══════════════════════════════════════════════════════════════
# ★ NEW FEATURE 1: MAINTENANCE SCHEDULING
# ══════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("### 📅 Maintenance Scheduling")
init_schedule()

with st.expander("➕ Schedule a Maintenance Task", expanded=False):
    sc1, sc2 = st.columns(2)
    with sc1:
        machine_ids = sorted(df['Machine_ID'].unique().tolist()) if 'Machine_ID' in df.columns else [f"M{i:03d}" for i in range(1,11)]
        sched_machine = st.selectbox("Machine ID", machine_ids, key='sched_mid')
        machine_types = sorted(df['Machine_Type'].unique().tolist()) if 'Machine_Type' in df.columns else list(REPAIR_COSTS.keys())
        sched_mtype   = st.selectbox("Machine Type", machine_types, key='sched_mtype')
        sched_task    = st.selectbox("Maintenance Task", [
            "Routine Inspection", "Oil Change", "Belt Replacement",
            "Bearing Replacement", "Sensor Calibration", "Full Overhaul",
            "Filter Replacement", "Lubrication", "Hydraulic Fluid Flush",
            "Electrical Check", "Vibration Analysis", "Thermal Imaging Scan"
        ], key='sched_task')
    with sc2:
        sched_date     = st.date_input("Scheduled Date", value=date.today() + timedelta(days=3), key='sched_date')
        sched_crew     = st.text_input("Assigned Crew / Technician", placeholder="e.g. Team A / Ravi Kumar", key='sched_crew')
        sched_downtime = st.number_input("Estimated Downtime (hours)", min_value=0.5, max_value=48.0, value=2.0, step=0.5, key='sched_dt')
        sched_priority = st.selectbox("Priority", ["🔴 Critical", "🟡 High", "🟢 Normal"], key='sched_prio')

    if st.button("📅 Add to Schedule", type="primary"):
        if sched_crew.strip() == "":
            st.error("Please assign a crew/technician.")
        else:
            add_schedule_entry(sched_machine, sched_mtype, sched_task, sched_date, sched_crew, sched_downtime, sched_priority)
            st.success(f"✅ Scheduled **{sched_task}** for **{sched_machine}** on {sched_date}")
            st.rerun()

if st.session_state.maintenance_schedule:
    sched_df = pd.DataFrame(st.session_state.maintenance_schedule)

    # Status updater
    for idx, row in sched_df.iterrows():
        col_a, col_b, col_c = st.columns([4, 2, 2])
        with col_a:
            color = "#ef4444" if "Critical" in row['priority'] else ("#f59e0b" if "High" in row['priority'] else "#22c55e")
            st.markdown(
                f"<div style='border-left:4px solid {color}; padding:8px 12px; background:#1a1a2e; border-radius:6px; margin:4px 0'>"
                f"<b>{row['machine_id']}</b> ({row['machine_type']}) — {row['task']}<br>"
                f"<small>📅 {row['scheduled_date']} | 👷 {row['crew']} | ⏱️ {row['est_downtime_hrs']}h | {row['priority']} | Status: <b>{row['status']}</b></small>"
                f"</div>", unsafe_allow_html=True
            )
        with col_b:
            if st.button("✅ Mark Complete", key=f"complete_{idx}"):
                st.session_state.maintenance_schedule[idx]['status'] = 'Completed'
                st.rerun()
        with col_c:
            if st.button("🗑️ Remove", key=f"remove_{idx}"):
                st.session_state.maintenance_schedule.pop(idx)
                st.rerun()

    # Download schedule
    st.download_button(
        "⬇️ Download Schedule CSV",
        data=sched_df.to_csv(index=False).encode('utf-8'),
        file_name="maintenance_schedule.csv",
        mime="text/csv"
    )

    # Timeline chart
    if len(sched_df) > 0:
        sched_df['start'] = pd.to_datetime(sched_df['scheduled_date'])
        sched_df['end']   = sched_df['start'] + pd.to_timedelta(sched_df['est_downtime_hrs'], unit='h')
        fig_gantt = px.timeline(
            sched_df, x_start='start', x_end='end',
            y='machine_id', color='priority',
            title='📅 Maintenance Schedule — Gantt View',
            color_discrete_map={
                '🔴 Critical': '#ef4444',
                '🟡 High':     '#f59e0b',
                '🟢 Normal':   '#22c55e',
            },
            hover_data=['task','crew','est_downtime_hrs','status']
        )
        fig_gantt.update_yaxes(autorange="reversed")
        st.plotly_chart(fig_gantt, use_container_width=True)
else:
    st.info("No maintenance tasks scheduled yet. Use the form above to add tasks.")

# ══════════════════════════════════════════════════════════════
# ★ NEW FEATURE 4: MAINTENANCE HISTORY LOG
# ══════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("### 📋 Maintenance History Log")
init_maintenance_history()

with st.expander("➕ Log a Completed Maintenance Action", expanded=False):
    hl1, hl2 = st.columns(2)
    with hl1:
        log_mid    = st.selectbox("Machine ID", sorted(df['Machine_ID'].unique().tolist()) if 'Machine_ID' in df.columns else ["M001"], key='log_mid')
        log_mtype  = st.selectbox("Machine Type", sorted(df['Machine_Type'].unique().tolist()) if 'Machine_Type' in df.columns else list(REPAIR_COSTS.keys()), key='log_mtype')
        log_action = st.selectbox("Action Performed", [
            "Oil Change", "Belt Replacement", "Bearing Replacement",
            "Sensor Calibration", "Full Overhaul", "Filter Replacement",
            "Lubrication", "Hydraulic Fluid Flush", "Electrical Repair",
            "Vibration Damping", "Thermal Insulation", "Software Update"
        ], key='log_action')
    with hl2:
        log_tech        = st.text_input("Technician Name", placeholder="e.g. Ravi Kumar", key='log_tech')
        log_before      = st.number_input("Health Score BEFORE (%)", min_value=0.0, max_value=100.0, value=35.0, step=1.0, key='log_before')
        log_after       = st.number_input("Health Score AFTER (%)",  min_value=0.0, max_value=100.0, value=78.0, step=1.0, key='log_after')
    log_notes = st.text_area("Technician Notes", placeholder="Describe what was found and what was done...", key='log_notes')

    if st.button("📝 Save to History Log", type="primary"):
        if log_tech.strip() == "":
            st.error("Please enter the technician's name.")
        else:
            add_history_entry(log_mid, log_mtype, log_action, log_tech, log_notes, log_before, log_after)
            st.success(f"✅ Logged **{log_action}** on **{log_mid}** by {log_tech}")
            st.rerun()

if st.session_state.maintenance_history:
    hist_df = pd.DataFrame(st.session_state.maintenance_history)

    # Summary metrics
    hm1, hm2, hm3, hm4 = st.columns(4)
    hm1.metric("📋 Total Actions Logged",  len(hist_df))
    hm2.metric("🏭 Unique Machines Serviced", hist_df['machine_id'].nunique())
    hm3.metric("💚 Avg Health Improvement", f"+{hist_df['delta'].mean():.1f}%")
    hm4.metric("🔧 Most Common Action", hist_df['action'].value_counts().index[0] if len(hist_df) > 0 else "—")

    # Log table with color-coded delta
    for _, row in hist_df.iterrows():
        delta_color = "#22c55e" if row['delta'] >= 0 else "#ef4444"
        delta_icon  = "▲" if row['delta'] >= 0 else "▼"
        st.markdown(
            f"<div style='border:1px solid #333; padding:10px 14px; border-radius:8px; margin:6px 0; background:#111827'>"
            f"<b>🕐 {row['timestamp']}</b> &nbsp;|&nbsp; "
            f"<b>{row['machine_id']}</b> ({row['machine_type']}) &nbsp;|&nbsp; "
            f"🔧 {row['action']} &nbsp;|&nbsp; 👷 {row['technician']}<br>"
            f"Health: <b>{row['before_health']}%</b> → <b>{row['after_health']}%</b> "
            f"<span style='color:{delta_color}'><b>{delta_icon} {abs(row['delta'])}%</b></span><br>"
            f"<small>📝 {row['notes'] if row['notes'] else '(no notes)'}</small>"
            f"</div>",
            unsafe_allow_html=True
        )

    # Health improvement chart
    if len(hist_df) > 1:
        fig_hist = px.bar(
            hist_df, x='machine_id', y='delta',
            color='delta', color_continuous_scale='RdYlGn',
            title='Health Score Improvement per Maintenance Action',
            labels={'delta': 'Health Δ (%)', 'machine_id': 'Machine'},
            hover_data=['action','technician','before_health','after_health']
        )
        fig_hist.add_hline(y=0, line_dash="dash", line_color="gray")
        st.plotly_chart(fig_hist, use_container_width=True)

    st.download_button(
        "⬇️ Download History Log CSV",
        data=hist_df.to_csv(index=False).encode('utf-8'),
        file_name="maintenance_history_log.csv",
        mime="text/csv"
    )
else:
    st.info("No maintenance history logged yet. Use the form above to record completed actions.")

# ══════════════════════════════════════════════════════════════
# ★ ENHANCED AI BOT  (Voice-to-Action + Explanation + What-If)
# ══════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown(f"### {txt['ai_section']}")

# ── helpers ───────────────────────────────────────────────────
import re

TASK_LIST = [
    "Routine Inspection", "Oil Change", "Belt Replacement",
    "Bearing Replacement", "Sensor Calibration", "Full Overhaul",
    "Filter Replacement", "Lubrication", "Hydraulic Fluid Flush",
    "Electrical Check", "Vibration Analysis", "Thermal Imaging Scan"
]

DAY_MAP = {
    "monday":1,"tuesday":2,"wednesday":3,"thursday":4,
    "friday":5,"saturday":6,"sunday":7,
    "today":0,"tomorrow":1,"monday":1,
}

def next_weekday(day_name: str) -> date:
    """Return the next date matching the day name (or offset)."""
    day_name = day_name.lower().strip()
    today = date.today()
    if day_name == "today":
        return today
    if day_name == "tomorrow":
        return today + timedelta(days=1)
    target = {"monday":0,"tuesday":1,"wednesday":2,"thursday":3,
              "friday":4,"saturday":5,"sunday":6}.get(day_name)
    if target is None:
        return today + timedelta(days=3)
    days_ahead = (target - today.weekday()) % 7
    if days_ahead == 0:
        days_ahead = 7
    return today + timedelta(days=days_ahead)

def parse_voice_action(text: str):
    """
    Try to parse a scheduling intent from voice/text.
    Returns a dict with keys: machine_id, task, day_str, crew  — or None.
    """
    text_l = text.lower()

    # Must contain a scheduling verb
    if not any(kw in text_l for kw in ["schedule","book","plan","arrange","add","set up"]):
        return None

    # Machine ID  (e.g. M021, M1, machine 21)
    mid_match = re.search(r'\bm\s*0*(\d+)\b', text_l)
    if not mid_match:
        mid_match = re.search(r'machine\s*#?\s*0*(\d+)', text_l)
    machine_id = f"M{int(mid_match.group(1)):03d}" if mid_match else None

    # Day
    day_pattern = r'\b(today|tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b'
    day_match   = re.search(day_pattern, text_l)
    day_str     = day_match.group(1) if day_match else "friday"

    # Task — match keywords to TASK_LIST
    task = "Routine Inspection"
    task_keywords = {
        "oil":         "Oil Change",
        "belt":        "Belt Replacement",
        "bearing":     "Bearing Replacement",
        "calibrat":    "Sensor Calibration",
        "overhaul":    "Full Overhaul",
        "filter":      "Filter Replacement",
        "lubricat":    "Lubrication",
        "hydraulic":   "Hydraulic Fluid Flush",
        "electric":    "Electrical Check",
        "vibration":   "Vibration Analysis",
        "thermal":     "Thermal Imaging Scan",
        "inspect":     "Routine Inspection",
        "mainten":     "Routine Inspection",
        "repair":      "Full Overhaul",
        "fix":         "Full Overhaul",
        "check":       "Routine Inspection",
    }
    for kw, mapped in task_keywords.items():
        if kw in text_l:
            task = mapped
            break

    # Crew — "by <name>" or "for <name>" or "assign <name>"
    crew_match = re.search(r'(?:by|for|assign(?:ed)?(?: to)?)\s+([A-Za-z ]{2,25}?)(?:\s+on|\s+this|\s*$)', text)
    crew = crew_match.group(1).strip().title() if crew_match else "Unassigned"

    return {"machine_id": machine_id, "task": task, "day_str": day_str, "crew": crew}


def get_machine_row(machine_id: str):
    """Return the first row for a given machine ID as a dict."""
    if 'Machine_ID' not in df.columns:
        return {}
    rows = df[df['Machine_ID'] == machine_id]
    if rows.empty:
        return {}
    return rows.iloc[0].to_dict()


# ── AI Bot mode tabs ──────────────────────────────────────────
bot_tab1, bot_tab2, bot_tab3 = st.tabs([
    "💬 Ask AI  +  🎤 Voice-to-Action",
    "🔍 Explanation Mode",
    "📊 What-If Scenarios",
])

# ─────────────────────────────────────────────────────────────
# TAB 1 — Standard Q&A  +  Voice-to-Action
# ─────────────────────────────────────────────────────────────
with bot_tab1:
    st.markdown("Ask anything about your machines — or **speak a scheduling command** like *'Schedule M021 for bearing replacement on Friday'*.")

    if 'question' not in st.session_state:
        st.session_state.question = ''

    # Quick suggestion buttons
    q_cols = st.columns(4)
    for i, q in enumerate(txt['suggestions']):
        if q_cols[i].button(q, key=f'sug_{i}'):
            st.session_state.question = q

    # ── Voice input (now with action detection) ───────────────
    if SR_AVAILABLE:
        if st.button(txt['voice_btn'], key='voice_main'):
            r = sr.Recognizer()
            with st.spinner(txt['listening']):
                try:
                    with sr.Microphone() as source:
                        r.adjust_for_ambient_noise(source)
                        audio = r.listen(source, timeout=5)
                    voice_text = r.recognize_google(audio, language=txt['code'])
                    st.session_state.question = voice_text
                    st.success(f"{txt['heard']}: **{voice_text}**")

                    # ★ Voice-to-Action: try to parse a schedule command
                    action = parse_voice_action(voice_text)
                    if action:
                        mid      = action['machine_id']
                        task     = action['task']
                        day_str  = action['day_str']
                        crew     = action['crew']
                        sched_dt = next_weekday(day_str)

                        # Resolve machine type from data
                        mrow  = get_machine_row(mid) if mid else {}
                        mtype = mrow.get('Machine_Type', 'Machine')

                        # Confirm UI
                        st.info(
                            f"🎤 **Scheduling intent detected!**\n\n"
                            f"- Machine: **{mid or 'Unknown'}** ({mtype})\n"
                            f"- Task: **{task}**\n"
                            f"- Date: **{sched_dt}** ({day_str.title()})\n"
                            f"- Crew: **{crew}**"
                        )
                        col_yes, col_no = st.columns(2)
                        if col_yes.button("✅ Confirm & Add to Schedule", key='va_confirm'):
                            init_schedule()
                            add_schedule_entry(
                                mid or "Unknown", mtype, task,
                                sched_dt, crew, 2.0, "🟡 High"
                            )
                            st.success(f"✅ **{task}** for **{mid}** scheduled on {sched_dt}!")
                            st.rerun()
                        if col_no.button("❌ Cancel", key='va_cancel'):
                            st.info("Scheduling cancelled.")
                except sr.WaitTimeoutError:  st.error(txt['no_speech'])
                except sr.UnknownValueError: st.error(txt['no_speech'])
                except Exception as e:       st.error(f"Voice error: {e}")
    else:
        st.info("🎤 Voice input unavailable — install `speechrecognition` and `pyaudio` to enable.")

    # ── Text input — also supports typed scheduling commands ──
    question = st.text_input(txt['type_question'], value=st.session_state.question, key='main_q_input')

    # Check for typed scheduling intent before sending to AI
    typed_action = parse_voice_action(question) if question else None
    if typed_action and typed_action.get('machine_id'):
        mid      = typed_action['machine_id']
        task     = typed_action['task']
        day_str  = typed_action['day_str']
        crew     = typed_action['crew']
        sched_dt = next_weekday(day_str)
        mrow     = get_machine_row(mid)
        mtype    = mrow.get('Machine_Type', 'Machine')
        st.info(f"📅 Scheduling intent detected — **{task}** for **{mid}** on **{sched_dt}**")
        if st.button("✅ Add to Schedule", key='typed_sched_confirm'):
            init_schedule()
            add_schedule_entry(mid, mtype, task, sched_dt, crew, 2.0, "🟡 High")
            st.success(f"✅ Scheduled **{task}** for **{mid}** on {sched_dt}!")
            st.rerun()

    if st.button(txt['ask_btn'], key='ask_main') and question:
        with st.spinner(txt['thinking']):
            ctx = st.session_state.get('df_summary', df.head(20).to_string())
            if has_ml:
                high_ctx = df[df['Risk_Level']=='HIGH'][[c for c in
                    ['Machine_ID','Machine_Type','Temperature_C',
                     'Vibration_mms','Runtime_Hours','Failure_Probability_pct']
                    if c in df.columns]].head(10).to_string()
                full_ctx = f"Full data summary:\n{ctx}\n\nHIGH risk machines:\n{high_ctx}"
            else:
                full_ctx = f"Data:\n{ctx}"
            answer = ask_groq_fn(
                f"You are an expert predictive maintenance engineer.\n{full_ctx}\n\n"
                f"Answer in {lang} language with specific machine IDs and actionable advice: {question}",
                max_tokens=800)
            st.success(answer)
            if 'history' not in st.session_state:
                st.session_state.history = []
            st.session_state.history.append({'q': question, 'a': answer})

    if st.session_state.get('history'):
        with st.expander(txt['history']):
            for item in reversed(st.session_state.history):
                st.write(f"❓ {item['q']}")
                st.write(f"✅ {item['a']}")
                st.divider()

# ─────────────────────────────────────────────────────────────
# TAB 2 — EXPLANATION MODE
# ─────────────────────────────────────────────────────────────
with bot_tab2:
    st.markdown(
        "Select any machine and the AI will explain **in plain language** exactly why it has a "
        "high (or low) failure risk — based on its actual sensor readings."
    )

    if 'Machine_ID' not in df.columns:
        st.warning("No Machine_ID column found in data.")
    else:
        machine_ids_all = sorted(df['Machine_ID'].unique().tolist())

        # Pre-populate with highest risk machine if ML is available
        default_idx = 0
        if has_ml and 'Failure_Probability_pct' in df.columns:
            top_machine = df.loc[df['Failure_Probability_pct'].idxmax(), 'Machine_ID']
            if top_machine in machine_ids_all:
                default_idx = machine_ids_all.index(top_machine)

        explain_mid = st.selectbox(
            "Select Machine to Explain", machine_ids_all,
            index=default_idx, key='explain_mid'
        )

        # Show live sensor snapshot
        mrow = get_machine_row(explain_mid)
        if mrow:
            snap_cols = st.columns(5)
            sensor_display = [
                ("🌡️ Temp",       mrow.get('Temperature_C'),   "°C"),
                ("📳 Vibration",   mrow.get('Vibration_mms'),   " mm/s"),
                ("⏱️ Runtime",     mrow.get('Runtime_Hours'),   " hrs"),
                ("💚 Health",      mrow.get('Health_Score'),    "%"),
                ("🔴 Failure Prob",mrow.get('Failure_Probability_pct'), "%"),
            ]
            for col, (label, val, unit) in zip(snap_cols, sensor_display):
                if val is not None:
                    col.metric(label, f"{round(float(val), 1)}{unit}")

        if st.button("🔍 Explain This Machine", type="primary", key='explain_btn'):
            mrow = get_machine_row(explain_mid)
            if not mrow:
                st.error("Machine not found in data.")
            else:
                sensor_str = "\n".join([
                    f"  - {k}: {v}"
                    for k, v in mrow.items()
                    if k not in ['Machine_ID'] and not isinstance(v, str) or k == 'Machine_Type'
                ])
                explain_prompt = f"""You are a senior factory maintenance engineer explaining a machine's risk status to a non-technical floor operator.

Machine: {explain_mid}
Type: {mrow.get('Machine_Type', 'Unknown')}
Sensor Readings:
{sensor_str}

Write a clear, plain-language explanation (3-5 sentences) that:
1. States the overall risk level and failure probability
2. Identifies the TOP 2-3 specific sensor readings that are most concerning and WHY each one is dangerous
3. Describes what physical problem each bad reading likely indicates (e.g. overheating bearing, worn belt, low lubrication)
4. Gives one immediate action the operator should take

Use simple language — no jargon. Write in {lang} language. Be specific with numbers."""

                with st.spinner("🔍 Analysing machine sensors..."):
                    explanation = ask_groq_fn(explain_prompt, max_tokens=600)

                st.markdown(
                    f"<div style='background:#1a2744; border-left:4px solid #3b82f6; "
                    f"padding:16px 20px; border-radius:8px; margin-top:12px;'>"
                    f"<b>🔍 AI Explanation for {explain_mid}</b><br><br>{explanation.replace(chr(10), '<br>')}"
                    f"</div>",
                    unsafe_allow_html=True
                )

                # Voice-to-Action shortcut after explanation
                st.markdown("**Quick Action:**")
                qa1, qa2 = st.columns(2)
                if qa1.button(f"📅 Schedule {explain_mid} for Maintenance", key='explain_sched'):
                    mtype = mrow.get('Machine_Type', 'Machine')
                    init_schedule()
                    add_schedule_entry(
                        explain_mid, mtype, "Full Overhaul",
                        date.today() + timedelta(days=1),
                        "Unassigned", 4.0, "🔴 Critical"
                    )
                    st.success(f"✅ {explain_mid} added to schedule for tomorrow — Full Overhaul!")
                    st.rerun()
                if qa2.button("📋 Save Explanation to History", key='explain_hist'):
                    if 'history' not in st.session_state:
                        st.session_state.history = []
                    st.session_state.history.append({
                        'q': f"Explain {explain_mid}",
                        'a': explanation
                    })
                    st.success("Saved to chat history.")

# ─────────────────────────────────────────────────────────────
# TAB 3 — WHAT-IF SCENARIOS
# ─────────────────────────────────────────────────────────────
with bot_tab3:
    st.markdown(
        "Run **hypothetical cost-benefit scenarios** — ask what would happen if you took a specific "
        "maintenance action on a machine today vs waiting."
    )

    wi_col1, wi_col2 = st.columns(2)

    with wi_col1:
        wi_machine = st.selectbox(
            "Machine", sorted(df['Machine_ID'].unique().tolist()) if 'Machine_ID' in df.columns else ["M001"],
            key='wi_machine'
        )
        wi_action = st.selectbox("Proposed Action", [
            "Replace bearings", "Change oil & filters", "Replace conveyor belt",
            "Full overhaul / rebuild", "Sensor recalibration",
            "Hydraulic fluid flush", "Electrical rewiring",
            "Replace motor", "Lubrication service", "Custom action..."
        ], key='wi_action')
        if wi_action == "Custom action...":
            wi_action = st.text_input("Describe the action", key='wi_custom')

    with wi_col2:
        wi_timeframe = st.selectbox("Projection Period", [
            "1 month", "3 months", "6 months", "1 year", "2 years"
        ], index=2, key='wi_timeframe')
        wi_action_cost = st.number_input(
            "Estimated Action Cost (₹)", min_value=0, max_value=500000,
            value=15000, step=1000, key='wi_cost'
        )
        wi_downtime_saved = st.number_input(
            "Expected Downtime Reduction (%)", min_value=0, max_value=100,
            value=70, step=5, key='wi_dt_saved'
        )

    # Quick preset scenario buttons
    st.markdown("**Quick Scenarios:**")
    ps1, ps2, ps3, ps4 = st.columns(4)
    if ps1.button("🔩 Replace bearings M021", key='ps1'):
        st.session_state['wi_preset'] = f"If I replace the bearings on M021 now, what is the projected cost saving over 6 months compared to letting it run until failure?"
    if ps2.button("🛢️ Oil change top 5 machines", key='ps2'):
        st.session_state['wi_preset'] = f"If I perform an oil change on the 5 highest-risk machines this week, what downtime and cost savings can I expect over 3 months?"
    if ps3.button("⚙️ Full overhaul vs patch", key='ps3'):
        st.session_state['wi_preset'] = f"For the highest-risk machine, compare the cost of a full overhaul now vs patching it every month for 6 months. Which is cheaper?"
    if ps4.button("📊 Preventive vs reactive", key='ps4'):
        st.session_state['wi_preset'] = f"What is the total projected saving over 1 year if I switch from reactive to preventive maintenance for all HIGH risk machines?"

    # Scenario text box
    default_scenario = st.session_state.get('wi_preset', '')
    wi_scenario = st.text_area(
        "Or describe your own scenario:",
        value=default_scenario,
        placeholder="e.g. If I replace M021's bearings now, what's the projected cost saving over 6 months?",
        height=80, key='wi_scenario_text'
    )

    if st.button("📊 Run What-If Analysis", type="primary", key='wi_run'):
        mrow  = get_machine_row(wi_machine)
        mtype = mrow.get('Machine_Type', 'Machine') if mrow else 'Machine'
        fp    = mrow.get('Failure_Probability_pct', 80) if mrow else 80
        hs    = mrow.get('Health_Score', 40) if mrow else 40
        rt    = mrow.get('Runtime_Hours', 5000) if mrow else 5000

        costs = REPAIR_COSTS.get(mtype, REPAIR_COSTS['Machine'])
        downtime_hr_cost = costs['downtime_per_hr']
        replace_cost     = costs['replace']

        scenario_text = wi_scenario.strip() or (
            f"If I {wi_action} on {wi_machine} now at a cost of ₹{wi_action_cost:,}, "
            f"what are the projected savings over {wi_timeframe}?"
        )

        whatif_prompt = f"""You are a factory economics and maintenance ROI expert.

Machine: {wi_machine} (Type: {mtype})
Current Status:
  - Failure Probability: {fp}%
  - Health Score: {hs}%
  - Runtime Hours: {rt}h
  - Downtime cost per hour: ₹{downtime_hr_cost}
  - Replacement cost: ₹{replace_cost:,}
  - Proposed action cost: ₹{wi_action_cost:,}
  - Expected downtime reduction: {wi_downtime_saved}%
  - Projection period: {wi_timeframe}

Scenario Question: {scenario_text}

Provide a structured financial analysis in {lang} language with:
1. **Current Risk Cost** — estimated cost of doing nothing (failure probability × downtime cost × projected failures)
2. **Cost of Action** — upfront investment + any recurring costs
3. **Projected Saving** — net saving over the {wi_timeframe} period with calculation breakdown
4. **ROI %** — return on investment
5. **Payback Period** — how many weeks/months until the action pays for itself
6. **Recommendation** — Act now / Wait / Monitor with clear reasoning

Use specific rupee amounts (₹). Show your arithmetic clearly. Be realistic, not optimistic."""

        with st.spinner("📊 Running financial scenario analysis..."):
            wi_result = ask_groq_fn(whatif_prompt, max_tokens=900)

        st.markdown(
            f"<div style='background:#0f2718; border-left:4px solid #22c55e; "
            f"padding:16px 20px; border-radius:8px; margin-top:12px;'>"
            f"<b>📊 What-If Analysis: {wi_machine} — {wi_action}</b><br><br>"
            f"{wi_result.replace(chr(10), '<br>')}"
            f"</div>",
            unsafe_allow_html=True
        )

        # Save to history
        if 'history' not in st.session_state:
            st.session_state.history = []
        st.session_state.history.append({
            'q': f"What-If: {scenario_text}",
            'a': wi_result
        })

        # Offer to schedule the action if ROI looks good
        st.markdown("---")
        act_c1, act_c2 = st.columns(2)
        if act_c1.button(f"📅 Schedule '{wi_action}' for {wi_machine}", key='wi_sched'):
            init_schedule()
            add_schedule_entry(
                wi_machine, mtype, wi_action if wi_action in TASK_LIST else "Full Overhaul",
                date.today() + timedelta(days=2), "Unassigned", 4.0, "🔴 Critical"
            )
            st.success(f"✅ '{wi_action}' for {wi_machine} added to the maintenance schedule!")
            st.rerun()
        act_c2.markdown(f"💡 *Scroll up to the Maintenance Schedule section to manage this task.*")


# ══════════════════════════════════════════════════════════════
# REPORTING & COLLABORATION
# ══════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("### 📤 Reporting & Collaboration")

rep_tab1, rep_tab2, rep_tab3, rep_tab4 = st.tabs([
    "📧 Email Reports",
    "📊 Export PDF / Excel",
    "📝 Team Annotations",
    "🛡 Role Management",
])

# ─────────────────────────────────────────────────────────────
# TAB 1 — SCHEDULED EMAIL REPORTS
# ─────────────────────────────────────────────────────────────
with rep_tab1:
    st.markdown(
        "Configure SMTP settings and recipient list to send **daily or weekly "
        "digest emails** to plant managers with key risk metrics."
    )
    if not can('email_config'):
        st.info("📧 Email configuration is available to Manager and Admin roles only.")

    with st.expander("⚙️ SMTP Configuration", expanded=False):
        em1, em2 = st.columns(2)
        with em1:
            smtp_host = st.text_input("SMTP Host", value=os.getenv("SMTP_HOST","smtp.gmail.com"), key="smtp_host")
            smtp_port = st.number_input("SMTP Port", value=587, key="smtp_port")
            smtp_user = st.text_input("Sender Email", value=os.getenv("SMTP_USER",""), key="smtp_user")
        with em2:
            smtp_pass = st.text_input("App Password", type="password", value=os.getenv("SMTP_PASS",""), key="smtp_pass")
            recipients_raw = st.text_area("Recipients (one per line)",
                placeholder="manager@factory.com\noperations@factory.com", key="smtp_recipients")

    freq_col, time_col = st.columns(2)
    with freq_col:
        email_freq = st.selectbox("Report Frequency", ["Daily (7am)", "Daily (6pm)", "Weekly (Monday 8am)", "Weekly (Friday 5pm)", "Send Now"], key="email_freq")
    with time_col:
        email_content = st.multiselect("Include in Email", [
            "Fleet KPIs", "HIGH Risk Machines", "Cost Estimates",
            "Maintenance Schedule", "History Log Summary"
        ], default=["Fleet KPIs","HIGH Risk Machines"], key="email_content")

    email_btn_disabled = not can("email_config")
    if st.button("📧 Send Test Email Now", type="primary", key="send_email", disabled=email_btn_disabled, help="Requires Manager or Admin role" if email_btn_disabled else None):
        recipients = [r.strip() for r in recipients_raw.splitlines() if r.strip()]
        if not recipients:
            st.error("Please enter at least one recipient email.")
        elif not smtp_user or not smtp_pass:
            st.error("Please enter SMTP credentials.")
        else:
            # Build HTML digest
            lines = [
                "<h2 style=\"color:#F97316\">AutoAnalyst — Maintenance Digest</h2>",
                f"<p><b>Generated:</b> {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>",
                f"<p><b>Reported by:</b> {current_user_name()} ({current_role()})</p><hr>",
            ]
            if "Fleet KPIs" in email_content:
                lines.append(f"<h3>Fleet KPIs</h3><ul>"
                             f"<li>Total Machines: {total_machines}</li>"
                             f"<li>Avg Health: {avg_health}%</li>"
                             f"<li>Avg Temp: {avg_temp}°C</li></ul>")
            if "HIGH Risk Machines" in email_content and has_ml:
                hr = df[df["Risk_Level"]=="HIGH"]
                if "Machine_ID" in hr.columns:
                    hr = hr.drop_duplicates("Machine_ID")
                lines.append(f"<h3 style=\"color:red\">HIGH Risk Machines ({len(hr)})</h3><ul>")
                for _, row in hr.head(10).iterrows():
                    lines.append(f"<li><b>{row.get('Machine_ID','?')}</b> ({row.get('Machine_Type','')}) — {row.get('Failure_Probability_pct',0)}% failure probability</li>")
                lines.append("</ul>")
            if "Cost Estimates" in email_content and has_ml:
                total_cost = sum(
                    get_cost_estimate(r.get("Machine_Type","Machine"), r.get("Failure_Probability_pct",80))[0]
                    for _, r in df[df["Risk_Level"]=="HIGH"].drop_duplicates("Machine_ID").iterrows()
                ) if "Machine_ID" in df.columns else 0
                lines.append(f"<h3>Estimated Cost of Inaction</h3><p>Rs {total_cost:,} for HIGH risk fleet</p>")
            if "Maintenance Schedule" in email_content and st.session_state.get("maintenance_schedule"):
                lines.append(f"<h3>Scheduled Tasks</h3><ul>")
                for t in st.session_state.maintenance_schedule[:5]:
                    lines.append(f"<li>{t['machine_id']} — {t['task']} on {t['scheduled_date']} ({t['status']})</li>")
                lines.append("</ul>")
            body_html = "".join(lines)
            try:
                send_email_report(
                    smtp_host, int(smtp_port), smtp_user, smtp_pass,
                    recipients,
                    subject=f"AutoAnalyst Digest — {datetime.now().strftime('%Y-%m-%d')}",
                    body_html=body_html
                )
                st.success(f"📧 Email sent to: {', '.join(recipients)}")
            except Exception as e:
                st.error(f"Email failed: {e}")
                st.info("Tip: For Gmail use an App Password (not your main password). Enable 2FA first.")

    st.markdown("---")
    st.info(
        "⏰ **Automated scheduling** requires a background job runner (e.g. cron, APScheduler, or "
        "Streamlit Cloud scheduled runs). The Send Now button works immediately with valid SMTP credentials."
    )

# ─────────────────────────────────────────────────────────────
# TAB 2 — EXPORT PDF / EXCEL
# ─────────────────────────────────────────────────────────────
with rep_tab2:
    st.markdown("One-click exports of the current dashboard state.")

    ex1, ex2 = st.columns(2)

    # ── EXCEL EXPORT ─────────────────────────────────────
    with ex1:
            st.markdown("#### 📊 Excel Export")
            xl_sheets = st.multiselect("Include sheets", [
                "Fleet Status", "Maintenance Schedule", "Maintenance History", "Annotations"
            ], default=["Fleet Status","Maintenance Schedule"], key="xl_sheets")

            if st.button("⬇️ Download Excel (.xlsx)", key="dl_excel"):
                if not EXCEL_AVAILABLE:
                    st.error("openpyxl not installed. Run: pip install openpyxl")
                else:
                    export_df = df.copy()
                    # Add annotations column if requested
                    if "Annotations" in xl_sheets and "Machine_ID" in df.columns:
                        init_annotations()
                        def get_ann_str(mid):
                            anns = get_annotations(mid)
                            if not anns:
                                return ""
                            return " | ".join([f"{a['timestamp']} [{a['author']}]: {a['note']}" for a in anns])
                        export_df["Annotations"] = export_df["Machine_ID"].apply(get_ann_str)

                    xl_bytes = build_excel(
                        export_df,
                        st.session_state.get("maintenance_schedule", []) if "Maintenance Schedule" in xl_sheets else [],
                        st.session_state.get("maintenance_history", [])  if "Maintenance History" in xl_sheets else [],
                    )
                    st.download_button(
                        "📥 Click to Save Excel",
                        data=xl_bytes,
                        file_name=f"autoanalyst_export_{date.today()}.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        key="save_excel"
                    )
                    st.success("Excel file ready!")

    # ── PDF EXPORT ───────────────────────────────────────
    with ex2:
            st.markdown("#### 📄 PDF Report")
            pdf_sections = st.multiselect("Include sections", [
                "Fleet Summary", "Top Critical Machines", "AI Analysis"
            ], default=["Fleet Summary","Top Critical Machines","AI Analysis"], key="pdf_sections")

            if st.button("⬇️ Download PDF Report", key="dl_pdf"):
                if not PDF_AVAILABLE:
                    st.error("reportlab not installed. Run: pip install reportlab")
                else:
                    fleet_summary = {}
                    if "Fleet Summary" in pdf_sections:
                        fleet_summary = {
                            "Total Machines": total_machines,
                            "Avg Health Score": f"{avg_health}%",
                            "Avg Temperature": f"{avg_temp}°C",
                        }
                        if has_ml:
                            fleet_summary["HIGH Risk Machines"] = high_risk
                            fleet_summary["MEDIUM Risk Machines"] = med_risk
                            fleet_summary["ML Accuracy"] = f"{ml_accuracy}%"

                    top_df = None
                    if "Top Critical Machines" in pdf_sections and has_ml:
                        top_df = df.nlargest(10, "Failure_Probability_pct")

                    report_text_pdf = ""
                    if "AI Analysis" in pdf_sections:
                        with st.spinner("Generating AI analysis for PDF..."):
                            if has_ml:
                                top5_str = df.nlargest(5,"Failure_Probability_pct")[[c for c in ["Machine_ID","Machine_Type","Failure_Probability_pct"] if c in df.columns]].to_string()
                                report_text_pdf = ask_groq_fn(
                                    f"Write a concise professional maintenance report in English.\n"
                                    f"Fleet: {total_machines} machines | HIGH: {high_risk} | MEDIUM: {med_risk}\n"
                                    f"Top machines:\n{top5_str}\nInclude: Key Findings, Immediate Actions, Conclusion.",
                                    max_tokens=600
                                )
                            else:
                                report_text_pdf = f"Fleet of {total_machines} machines. Avg health: {avg_health}%. Avg temp: {avg_temp}°C."

                    pdf_bytes = build_pdf_report(report_text_pdf, fleet_summary, top_df)
                    st.download_button(
                        "📥 Click to Save PDF",
                        data=pdf_bytes,
                        file_name=f"autoanalyst_report_{date.today()}.pdf",
                        mime="application/pdf",
                        key="save_pdf"
                    )
                    st.success("PDF report ready!")

# ─────────────────────────────────────────────────────────────
# TAB 3 — TEAM ANNOTATIONS
# ─────────────────────────────────────────────────────────────
with rep_tab3:
    st.markdown(
    "Leave notes on specific machines — visible to all team members. "
    "Great for shift handovers, observations, and quick status updates."
    )
    init_annotations()

    ann_col1, ann_col2 = st.columns([1, 1])
    with ann_col1:
            ann_machine = st.selectbox(
                "Machine to Annotate",
                sorted(df["Machine_ID"].unique().tolist()) if "Machine_ID" in df.columns else ["M001"],
                key="ann_machine"
            )
    with ann_col2:
            ann_tag = st.selectbox("Tag", [
                "✅ Checked — OK", "⚠️ Needs Attention", "🔴 Critical — Stop Machine",
                "🔧 Under Maintenance", "🟢 Maintenance Complete", "📝 General Note"
            ], key="ann_tag")

    ann_note_text = st.text_area(
            "Note",
            placeholder=f"e.g. Checked belt tension {date.today()} — OK. No abnormal sounds.",
            key="ann_note_text"
    )

    if st.button("📝 Save Annotation", type="primary", key="save_ann"):
            if ann_note_text.strip():
                full_note = f"[{ann_tag}] {ann_note_text.strip()}"
                add_annotation(ann_machine, full_note, current_user_name(), current_role())
                st.success(f"Annotation saved on {ann_machine}.")
                st.rerun()
            else:
                st.error("Please enter a note.")

    st.markdown("---")
    st.markdown("#### All Annotations")

    # Filter & search
    search_ann = st.text_input("🔍 Search annotations", placeholder="machine ID, keyword...", key="ann_search")

    all_annotations = []
    for mid, notes in st.session_state.machine_annotations.items():
            for note in notes:
                all_annotations.append({"machine_id": mid, **note})

    if all_annotations:
            ann_df = pd.DataFrame(all_annotations).sort_values("timestamp", ascending=False)
            if search_ann:
                mask = (
                    ann_df["machine_id"].str.contains(search_ann, case=False, na=False) |
                    ann_df["note"].str.contains(search_ann, case=False, na=False) |
                    ann_df["author"].str.contains(search_ann, case=False, na=False)
                )
                ann_df = ann_df[mask]

            for _, row in ann_df.iterrows():
                tag_color = "#22c55e" if "✅" in row["note"] else ("#ef4444" if "🔴" in row["note"] else ("#f59e0b" if "⚠️" in row["note"] else "#3b82f6"))
                st.markdown(
                    f"<div style='border-left:3px solid {tag_color}; background:#111827; "
                    f"padding:10px 14px; border-radius:6px; margin:5px 0;'>"
                    f"<b>{row['machine_id']}</b> &nbsp;"
                    f"<span style='color:#aaa;font-size:0.8rem;'>{row['timestamp']} by {row['author']} ({row['role']})</span><br>"
                    f"{row['note']}"
                    f"</div>",
                    unsafe_allow_html=True
                )

            # Export annotations
            st.download_button(
                "⬇️ Export Annotations CSV",
                data=ann_df.to_csv(index=False).encode("utf-8"),
                file_name=f"annotations_{date.today()}.csv",
                mime="text/csv",
                key="dl_ann"
            )
    else:
            st.info("No annotations yet. Add the first one above.")

# ─────────────────────────────────────────────────────────────
# TAB 4 — ROLE MANAGEMENT  (Admin only)
# ─────────────────────────────────────────────────────────────
with rep_tab4:
    if not can('manage_users'):
        role_info_cur = ROLES[current_role()]
        st.markdown(f"""
<div style='background:#1a1a2e;padding:16px 20px;border-radius:10px;border-left:4px solid {role_info_cur["color"]};margin-bottom:12px;'>
<b>{role_info_cur["emoji"]} Your Role: {role_info_cur["label"]}</b><br><br>
<b>What you can access:</b><br>
{"- View risk alerts and machine status<br>" if can("view_alerts") else ""}
{"- View KPIs and health metrics<br>" if can("view_kpi") else ""}
{"- View cost estimates<br>" if can("view_cost") else ""}
{"- Schedule maintenance tasks<br>" if can("schedule") else ""}
{"- Leave team annotations<br>" if can("annotate") else ""}
{"- Export PDF & Excel reports<br>" if can("export") else ""}
{"- Configure email reports<br>" if can("email_config") else ""}
{"- Manage users & roles<br>" if can("manage_users") else ""}
</div>""", unsafe_allow_html=True)
        st.info("Role management is restricted to Admins. Contact your admin to change your access level.")
    else:
        st.markdown("Manage team accounts and role permissions.")

        users = get_users()
        st.markdown("#### Current Users")
        for uname, udata in users.items():
            u1, u2, u3, u4 = st.columns([2, 2, 2, 1])
            u1.markdown(f"**{uname}**")
            u2.markdown(f"{ROLES[udata['role']]['emoji']} {udata['role'].title()}")
            u3.markdown(udata["name"])
            if u4.button("🗑️", key=f"del_{uname}") and uname != "admin":
                del st.session_state.user_accounts[uname]
                st.rerun()

        st.markdown("---")
        st.markdown("#### Add New User")
        nu1, nu2, nu3, nu4 = st.columns(4)
        new_uname    = nu1.text_input("Username",     key="new_uname")
        new_upass    = nu2.text_input("Password",     key="new_upass",    type="password")
        new_uname_dn = nu3.text_input("Display Name", key="new_uname_dn")
        new_role     = nu4.selectbox("Role",          list(ROLES.keys()),  key="new_role")

        if st.button("+ Add User", type="primary", key="add_user"):
            if not new_uname or not new_upass:
                st.error("Username and password are required.")
            elif new_uname in get_users():
                st.error("Username already exists.")
            else:
                get_users()[new_uname] = {
                    "password": hashlib.md5(new_upass.encode()).hexdigest(),
                    "role":     new_role,
                    "name":     new_uname_dn or new_uname.title(),
                }
                st.success(f"User '{new_uname}' ({new_role}) created.")
                st.rerun()

        st.markdown("---")
        st.markdown("#### Role Permission Matrix")
        perm_data = {
            "Permission":       ["View Alerts","View KPIs","View Costs","Schedule","Annotate","Export","Email Config","Manage Users"],
            "Operator 👷": ["✅","❌","❌","✅","✅","✅","❌","❌"],
            "Manager 📊":  ["✅","✅","✅","✅","✅","✅","✅","❌"],
            "Admin 🛡️":   ["✅","✅","✅","✅","✅","✅","✅","✅"],
        }
        st.dataframe(pd.DataFrame(perm_data), use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════
# EXECUTIVE REPORT
# ══════════════════════════════════════════════════════════════
st.markdown(f"### {txt['report_title']}")
if st.button(txt['report_btn']):
    with st.spinner(txt['generating']):
        if has_ml:
            high_cnt = df[df['Risk_Level']=='HIGH']['Machine_ID'].nunique() if 'Machine_ID' in df.columns else len(df[df['Risk_Level']=='HIGH'])
            med_cnt  = df[df['Risk_Level']=='MEDIUM']['Machine_ID'].nunique() if 'Machine_ID' in df.columns else len(df[df['Risk_Level']=='MEDIUM'])
            low_cnt  = total_machines - high_cnt - med_cnt
            top5     = df.nlargest(5,'Failure_Probability_pct')[[c for c in ['Machine_ID','Machine_Type','Failure_Probability_pct'] if c in df.columns]].to_string()

            # Include schedule and history context in report
            sched_ctx = ""
            if st.session_state.get('maintenance_schedule'):
                sched_ctx = f"\n\nScheduled maintenance tasks: {len(st.session_state.maintenance_schedule)} tasks pending."
            hist_ctx = ""
            if st.session_state.get('maintenance_history'):
                hist_ctx = f"\n\nRecent maintenance actions logged: {len(st.session_state.maintenance_history)} actions."

            report_prompt = (f"{txt['report_prompt']}\n\nFleet: {total_machines} machines | HIGH: {high_cnt} | MEDIUM: {med_cnt} | LOW: {low_cnt}\n"
                f"Avg health: {avg_health}% | ML Accuracy: {ml_accuracy}%\nTop 5 critical machines:\n{top5}"
                f"{sched_ctx}{hist_ctx}\n\n"
                f"Include: Executive Summary, Critical Findings, Immediate Actions (24h), Scheduled Maintenance, Cost of Inaction, Conclusion.")
        else:
            report_prompt = f"{txt['report_prompt']}\n\nData:\n{df.head(20).to_string()}"
        report = ask_groq_fn(report_prompt, max_tokens=1200)
        st.markdown(report)
        st.download_button("⬇️ Download Report", data=report.encode('utf-8'),
            file_name="maintenance_report.txt", mime="text/plain")

st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#555; font-size:0.8rem;'>
    ⚙️ AutoAnalyst — AI-Powered Predictive Maintenance | 16 Languages | Voice Input | Random Forest ML<br>
    📅 Maintenance Scheduling | 📋 History Log | 💰 Cost Estimator | ⚙️ Custom Thresholds<br>
    Built for Industry 4.0 | Powered by Groq LLM + scikit-learn
</div>
""", unsafe_allow_html=True)