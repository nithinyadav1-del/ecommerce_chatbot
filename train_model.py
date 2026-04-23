"""
train_model.py - Train and evaluate the NLP model
Run this ONCE before starting the Flask server.
Usage: python train_model.py
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.nlp_engine import (
    TextPreprocessor, IntentClassifier,
    EntityExtractor, SentimentAnalyzer, ChatbotEngine
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INTENTS_PATH = os.path.join(BASE_DIR, 'data', 'intents.json')


def test_preprocessing():
    print("\n" + "="*50)
    print("  STEP 1: TEXT PREPROCESSING TEST")
    print("="*50)
    
    preprocessor = TextPreprocessor()
    test_sentences = [
        "Where is my ORDER right now??",
        "I'm very ANGRY about the wrong item!",
        "Can you HELP me track shipment #12345",
        "Running quickly through the stores buying things"
    ]
    
    for sent in test_sentences:
        processed = preprocessor.preprocess(sent)
        pos = preprocessor.pos_tag(sent)
        print(f"\nOriginal : {sent}")
        print(f"Processed: {processed}")
        print(f"POS Tags : {pos[:5]}...")


def test_intent_classifier():
    print("\n" + "="*50)
    print("  STEP 2: INTENT CLASSIFICATION")
    print("="*50)
    
    classifier = IntentClassifier()
    print("Training model on intents.json dataset...")
    classifier.train(INTENTS_PATH)
    
    test_queries = [
        ("Hello there", "greeting"),
        ("Where is my order ORD-12345?", "order_status"),
        ("I want to cancel my purchase", "cancel_order"),
        ("How to return this product?", "return_order"),
        ("Refund not received yet", "refund_status"),
        ("Do you have any promo code?", "discount_coupon"),
        ("My payment failed", "payment_issue"),
        ("I received a broken item", "damaged_item"),
        ("Thank you so much!", "thanks"),
        ("This is terrible service!", "complaint"),
        ("xyzabc random nonsense", "unknown"),
    ]
    
    print(f"\n{'Query':<40} {'Predicted':<20} {'Confidence':<12} {'Correct?'}")
    print("-" * 85)
    
    correct = 0
    for query, expected in test_queries:
        predicted, confidence = classifier.predict(query)
        is_correct = "✅" if predicted == expected else "❌"
        if predicted == expected:
            correct += 1
        print(f"{query:<40} {predicted:<20} {confidence:.1%}       {is_correct}")
    
    print(f"\nAccuracy: {correct}/{len(test_queries)} = {correct/len(test_queries):.0%}")


def test_ner():
    print("\n" + "="*50)
    print("  STEP 3: NAMED ENTITY RECOGNITION")
    print("="*50)
    
    ner = EntityExtractor()
    test_texts = [
        "My order ORD-12345 hasn't arrived",
        "I paid ₹2499 for PROD-001 on 15/01/2024",
        "Contact me at rahul@gmail.com or 9876543210",
        "Use coupon SAVE20 for my order near pincode 110001",
        "Order #789012 placed on 2024-01-15 for ₹5999.00",
    ]
    
    for text in test_texts:
        entities = ner.extract(text)
        print(f"\nText    : {text}")
        print(f"Entities: {entities}")


def test_sentiment():
    print("\n" + "="*50)
    print("  STEP 4: SENTIMENT ANALYSIS")
    print("="*50)
    
    analyzer = SentimentAnalyzer()
    test_texts = [
        ("Great service! Very happy with my purchase", "positive"),
        ("This is terrible! I am very angry!", "negative"),
        ("I want to track my order", "neutral"),
        ("Absolutely worst experience ever. Pathetic!", "negative"),
        ("Amazing product! Extremely satisfied!", "positive"),
        ("When will my item arrive?", "neutral"),
        ("This is a scam! I'm very frustrated and angry", "negative"),
    ]
    
    print(f"\n{'Text':<45} {'Expected':<10} {'Got':<10} {'Score':<8} {'Urgent'}")
    print("-" * 90)
    
    for text, expected in test_texts:
        result = analyzer.analyze(text)
        correct = "✅" if result['sentiment'] == expected else "❌"
        print(f"{text[:44]:<45} {expected:<10} {result['sentiment']:<10} {result['score']:<8.2f} {'⚠️' if result['is_urgent'] else '—'} {correct}")


def test_full_pipeline():
    print("\n" + "="*50)
    print("  STEP 5: FULL NLP PIPELINE TEST")
    print("="*50)
    
    engine = ChatbotEngine(INTENTS_PATH)
    
    conversation = [
        "Hey there!",
        "I want to track my order ORD-12345",
        "The product arrived damaged, I'm very angry!",
        "I want to return it and get a refund",
        "Do you have any coupon codes?",
        "Thank you for your help, goodbye!",
    ]
    
    print("\nSimulating multi-turn conversation...\n")
    session_id = "test_session_001"
    
    for msg in conversation:
        result = engine.process(msg, session_id)
        print(f"👤 User   : {msg}")
        print(f"🤖 Bot    : {result['response'][:100]}...")
        print(f"   Intent : {result['intent']} ({result['confidence']:.0%}) | Sentiment: {result['sentiment']['sentiment']} | Entities: {result['entities']}")
        print()


if __name__ == '__main__':
    print("\n" + "🚀 "*10)
    print("  SHOPBOT NLP MODEL TRAINING & EVALUATION")
    print("🚀 "*10)
    
    os.makedirs(os.path.join(BASE_DIR, 'models'), exist_ok=True)
    
    test_preprocessing()
    test_intent_classifier()
    test_ner()
    test_sentiment()
    test_full_pipeline()
    
    print("\n" + "="*50)
    print("  ✅ ALL TESTS COMPLETE! Model saved.")
    print("  🚀 Now run: python app.py")
    print("="*50 + "\n")
