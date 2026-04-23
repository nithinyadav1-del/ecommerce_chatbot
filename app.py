"""
app.py - Flask Backend for AI Customer Support Chatbot
Run: python app.py
"""

from flask import Flask, request, jsonify, render_template
import os
import sys
import json
import uuid
import sqlite3
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.nlp_engine import ChatbotEngine

app = Flask(__name__)
app.secret_key = 'shopbot-secret-2024'

# ─── Paths ───────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INTENTS_PATH = os.path.join(BASE_DIR, 'data', 'intents.json')
DB_PATH = os.path.join(BASE_DIR, 'data', 'chatbot.db')

# ─── Initialize NLP Engine ───────────────
print("🚀 Initializing ShopBot NLP Engine...")
engine = ChatbotEngine(INTENTS_PATH)
print("✅ ShopBot is ready!")

# ─── Database Setup ──────────────────────
def init_db():
    """Initialize SQLite database with required tables"""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    # Conversation logs
    c.execute('''
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            user_message TEXT NOT NULL,
            bot_response TEXT NOT NULL,
            intent TEXT,
            confidence REAL,
            sentiment TEXT,
            is_urgent INTEGER DEFAULT 0,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    # Mock orders table (for demo)
    c.execute('''
        CREATE TABLE IF NOT EXISTS orders (
            order_id TEXT PRIMARY KEY,
            customer_name TEXT,
            product TEXT,
            status TEXT,
            amount REAL,
            order_date TEXT,
            estimated_delivery TEXT
        )
    ''')

    # Insert sample orders
    sample_orders = [
        ('ORD-12345', 'Rahul Sharma', 'Samsung Galaxy S24', 'In Transit', 45999.00, '2024-01-10', '2024-01-15'),
        ('ORD-67890', 'Priya Singh', 'Nike Air Max', 'Delivered', 8999.00, '2024-01-05', '2024-01-10'),
        ('ORD-11111', 'Amit Kumar', 'Apple AirPods Pro', 'Processing', 24999.00, '2024-01-12', '2024-01-18'),
        ('ORD-22222', 'Sneha Patel', 'Levi\'s Jeans', 'Shipped', 3499.00, '2024-01-08', '2024-01-14'),
        ('ORD-33333', 'Vikram Nair', 'Laptop Stand', 'Cancelled', 1299.00, '2024-01-03', 'N/A'),
    ]
    c.executemany('''
        INSERT OR IGNORE INTO orders 
        (order_id, customer_name, product, status, amount, order_date, estimated_delivery)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    ''', sample_orders)

    conn.commit()
    conn.close()


def log_conversation(session_id, user_msg, bot_response, intent, confidence, sentiment_data):
    """Log every conversation to database"""
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('''
            INSERT INTO conversations 
            (session_id, user_message, bot_response, intent, confidence, sentiment, is_urgent)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            session_id, user_msg, bot_response, intent, confidence,
            sentiment_data.get('sentiment', 'neutral'),
            1 if sentiment_data.get('is_urgent') else 0
        ))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"DB Error: {e}")


def get_order_from_db(order_id):
    """Fetch order details from database"""
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('SELECT * FROM orders WHERE order_id = ?', (order_id.upper(),))
        row = c.fetchone()
        conn.close()
        if row:
            return {
                'order_id': row[0], 'customer_name': row[1],
                'product': row[2], 'status': row[3],
                'amount': row[4], 'order_date': row[5],
                'estimated_delivery': row[6]
            }
    except:
        pass
    return None


# ─── Routes ──────────────────────────────

@app.route('/')
def index():
    """Serve the chat UI"""
    return render_template('index.html')


@app.route('/api/chat', methods=['POST'])
def chat():
    """Main chat endpoint"""
    data = request.get_json()

    if not data or 'message' not in data:
        return jsonify({'error': 'No message provided'}), 400

    user_message = data.get('message', '').strip()
    session_id = data.get('session_id', str(uuid.uuid4()))

    if not user_message:
        return jsonify({'error': 'Empty message'}), 400

    # Process through NLP engine
    result = engine.process(user_message, session_id)

    # Enhanced response for order queries
    order_data = None
    if result['entities'].get('order_id'):
        order_id = result['entities']['order_id'][0]
        order_data = get_order_from_db(order_id)
        if order_data and result['intent'] == 'order_status':
            status_emoji = {
                'Delivered': '✅', 'In Transit': '🚚',
                'Processing': '⏳', 'Shipped': '📦', 'Cancelled': '❌'
            }.get(order_data['status'], '📋')

            result['response'] = (
                f"Here's your order status:\n\n"
                f"{status_emoji} **Order:** {order_data['order_id']}\n"
                f"📦 **Product:** {order_data['product']}\n"
                f"🔄 **Status:** {order_data['status']}\n"
                f"💰 **Amount:** ₹{order_data['amount']:,.0f}\n"
                f"📅 **Est. Delivery:** {order_data['estimated_delivery']}"
            )

    # Log to database
    log_conversation(
        session_id, user_message, result['response'],
        result['intent'], result['confidence'], result['sentiment']
    )

    return jsonify({
        'response': result['response'],
        'intent': result['intent'],
        'confidence': result['confidence'],
        'sentiment': result['sentiment']['sentiment'],
        'is_urgent': result['sentiment']['is_urgent'],
        'entities': result['entities'],
        'order_data': order_data,
        'session_id': session_id,
        'timestamp': datetime.now().strftime('%H:%M')
    })


@app.route('/api/session/new', methods=['GET'])
def new_session():
    """Generate a new session ID"""
    session_id = str(uuid.uuid4())
    return jsonify({'session_id': session_id})


@app.route('/api/stats', methods=['GET'])
def stats():
    """Admin stats endpoint"""
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()

        c.execute('SELECT COUNT(*) FROM conversations')
        total = c.fetchone()[0]

        c.execute('SELECT intent, COUNT(*) as cnt FROM conversations GROUP BY intent ORDER BY cnt DESC LIMIT 5')
        top_intents = [{'intent': r[0], 'count': r[1]} for r in c.fetchall()]

        c.execute('SELECT sentiment, COUNT(*) FROM conversations GROUP BY sentiment')
        sentiment_dist = {r[0]: r[1] for r in c.fetchall()}

        c.execute('SELECT COUNT(*) FROM conversations WHERE is_urgent = 1')
        urgent = c.fetchone()[0]

        conn.close()
        return jsonify({
            'total_conversations': total,
            'top_intents': top_intents,
            'sentiment_distribution': sentiment_dist,
            'urgent_cases': urgent
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'healthy', 'model': 'loaded', 'version': '1.0.0'})


if __name__ == '__main__':
    init_db()
    print("\n" + "="*50)
    print("  🛍️  ShopBot - AI Customer Support Chatbot")
    print("="*50)
    print("  Running at: http://localhost:5000")
    print("  Press Ctrl+C to stop")
    print("="*50 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
