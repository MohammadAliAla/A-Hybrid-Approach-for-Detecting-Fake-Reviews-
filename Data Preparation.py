import pandas as pd
import numpy as np
import json
import re
import nltk

# Hazm Libararies
from hazm import (
    sent_tokenize,       # Word BreakDown from Text to Sentences 
    word_tokenize,       # Divide Text to Words
    stopwords_list,      # For a list of Persian stop words
    Lemmatizer,          # Find the roots of words
    POSTagger            # Label the role of parts of speech
)


try:
    nltk.data.find('corpora/stopwords')
except nltk.downloader.DownloadError:
    nltk.download('stopwords')
try:
    nltk.data.find('taggers/averaged_perceptron_tagger')
except nltk.downloader.DownloadError:
    nltk.download('averaged_perceptron_tagger')

#Hazm preprocessors
#Lemmatizer
lemmatizer = Lemmatizer()

# Persian Stopwords
persian_stopwords = stopwords_list()

#POS (POSTagger)

try:
    pos_tagger = POSTagger(model='resources/postagger.model') # If had a Stright Path
except Exception as e:
    print(f"Warning: Could not load Hazm POS Tagger model. POS tagging might not work. Error: {e}")
    pos_tagger = None

print("Libraries and Hazm preprocessors initialized.")

json_file_path = 'DigiCommjson.json' 

try:
    with open(json_file_path, 'r', encoding='utf-8') as f:
        full_json_data = json.load(f)

 
    if "result" in full_json_data and isinstance(full_json_data["result"], list):
        df = pd.DataFrame(full_json_data["result"])
    else:
        print(f"Error: JSON file '{json_file_path}' does not contain a 'result' key with a list of dictionaries.")
        exit()

    print(f"DataFrame loaded successfully from '{json_file_path}':")
    print(df.head())
    print("\nDataFrame Info:")
    df.info()

except FileNotFoundError:
    print(f"Error: The file '{json_file_path}' was not found. Please ensure the file exists in the specified path.")
    exit()
except json.JSONDecodeError:
    print(f"Error: Could not decode JSON from '{json_file_path}'. Please check file format and content.")
    exit()
except Exception as e:
    print(f"An unexpected error occurred during file loading: {e}")
    exit()


required_columns = ['product_id', 'confirmed_at', 'comment']
if not all(col in df.columns for col in required_columns):
    print(f"Error: One or more required columns ({', '.join(required_columns)}) are not found in the DataFrame.")
    exit()

def normalize_persian_text(text):
    if not isinstance(text, str):
        return ""
    # Converting Arabic characters to Persian and standardizing them
    text = text.replace('ی', 'ی').replace('ك', 'ک').replace('ژ', 'ژ')
    text = text.replace('أ', 'ا').replace('إ', 'ا').replace('ة', 'ه')
    text = text.replace('ي', 'ی').replace('ئ', 'ی').replace('ؤ', 'و')
    text = text.replace('\u200C', ' ')
    text = text.replace('\r', ' ').replace('\n', ' ')
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def remove_punctuations_and_numbers(text):
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\d+', '', text)
    return text

def remove_stopwords_and_lemmatize(text):
    if not text:
        return ""
    tokens = word_tokenize(text)
    lemmas = [lemmatizer.lemmatize(word) for word in tokens]
    filtered_tokens = [word for word in lemmas if word not in persian_stopwords]
    return " ".join(filtered_tokens)

# Apply preprocessing functions to the 'comment' column
print("\nApplying text preprocessing steps...")
df['cleaned_comment'] = df['comment'].apply(normalize_persian_text)
df['cleaned_comment'] = df['cleaned_comment'].apply(remove_punctuations_and_numbers)
df['cleaned_comment'] = df['cleaned_comment'].apply(remove_stopwords_and_lemmatize)

# Delete comments that are empty after cleaning
initial_rows = len(df)
df.dropna(subset=['cleaned_comment'], inplace=True)
df = df[df['cleaned_comment'].str.strip() != '']
df = df[df['cleaned_comment'].str.len() > 5] 
rows_after_cleaning = len(df)
print(f"Removed {initial_rows - rows_after_cleaning} rows due to empty or very short comments after cleaning.")


print("\nComments after preprocessing (first 5 rows):")
print(df[['comment', 'cleaned_comment']].head())

# Placeholder for Sentiment Analysis Model (replace with a trained sklearn/TensorFlow/Keras model)
def dummy_sentiment_model(comment_text):
    positive_keywords = ["عالی", "خوب", "راضیم", "فوق العاده", "بهترین", "پیشنهاد میکنم", "بی نظیر", "زیباست", "مناسبه"]
    negative_keywords = ["بد", "ضعیف", "ناراضی", "افتضاح", "مشکل", "توصیه نمیکنم", "کم", "سخت", "دشوار", "گیر میکنه", "معیوب", "خراب", "اذیت", "فاجعه", "سیمش", "باکلاس", "پایین", "هزینه", "طولانی"] # اضافه کردن کلمات منفی از نمونه‌ها
    
    score = 0
    # We give points for positive and negative words.
    for keyword in positive_keywords:
        if keyword in comment_text:
            score += 1
    for keyword in negative_keywords:
        if keyword in comment_text:
            score -= 1
            
    # Convert score to emotional label and rating 1 to 5
    if score >= 1:
        return "positive", 5
    elif score == 0:
        return "neutral", 3
    else: # score < 0
        return "negative", 1

print("\nAdding estimated sentiment and ratings (using a dummy model)...")

# Apply dummy model to 'cleaned_comment' column (use pd.Series to split tuple output into two columns)
df[['sentiment_label', 'rating']] = df['cleaned_comment'].apply(lambda x: pd.Series(dummy_sentiment_model(x)))

print("DataFrame with estimated sentiment and ratings (first 5 rows):")
print(df[['comment', 'cleaned_comment', 'sentiment_label', 'rating']].head())

# --- Placeholder for Fake Review Detection Model (replace with your trained model) ---
def dummy_fake_review_detector(comment_text, sentiment_label, rating):
    is_fake_score = 0
    
# Hypothetical Rule 1: Exaggerated emotions (e.g., overly positive or negative with strong words)
    if sentiment_label == "positive" and rating == 5:
        if "واقعاااا" in comment_text or "بی نظیره" in comment_text or "فوق العادست" in comment_text or "حرف اول و میزنه" in comment_text:
            is_fake_score += 2
    if sentiment_label == "negative" and rating == 1:
        if "متاسفانه عمر مفید این ماشین کم هست" in comment_text or "فاجعه هست" in comment_text or "اذیت" in comment_text:
            is_fake_score += 2

    # Hypothetical Rule 2: Unusual review length
    word_count = len(word_tokenize(comment_text))
    if word_count < 8 or word_count > 150:
        is_fake_score += 1

    # Hypothetical Rule 3: Suspicious words common in fake reviews (needs deeper dataset analysis, e.g., "Unbelievably amazing", "You won’t believe it")
    suspicious_phrases_fake = [
        "شاید باورتون نشه", "باورنکردنی", "واقعا نمی‌دونم این حرف از کجاش در میاره",
        "طبق تجربه من و اطرافیانم", "پرسنل زحمتکش دیجی کالا", "بچه داره ازدست میره",
        "خیلی ممنون.", "مبلغی بیشتر پرداخت کنید", "ببخشید طولانی شد",
        "زیاد اهل نظر گذاشتن نیستم ولی گفتم شاید برای بقیه سودمند باشه",
        "پیشنهاد ویژه بود", "مرسی دیجی کالا", "با تشکر از دیجی کالا", "کیفیت ساختش فوق‌العاده است",
        "نمای خوبی به میز تلویزیون داده", "گزینه‌های بهتر", "تنها ضعفی که دیدم",
        "این مدل رو خیلی ها خریدن", "این چاقو همه کاره یه جاهایی به کارتون میاد که خودتون هم فکرش رو نمی کنید",
        "اگر کالایی ک میخرید اصل باشه", "فیک زیاد داره", "حرف اول و میزنه",
        "هیچ ایرادی هم ندیدم تا حالا", "همیشه بصورت ۲۴ ساعته روشنه", "کمی سخته", "خوش دست نیست",
        "عدم وجود", "نبود", "ناقص", "ضعیفه برا بازی اذیت می کنه", "هنگ کنه",
        "لوازم یدکی بسیار گرون هست", "لوازمش تو بازار زیاد باشه", "خدمات پس از فروش این گوشی طولانی و پر هزینه است",
        "برخورد کارکنان مجموعه هم اصلا راضی کننده نیست", "انگار ارث پدرشون را از شما میخوان",
        "متاسفانه بعد در موردش توی سایت های خارجی سرچ کردم", "فاجعه هست", "گارانتی هم تماس گرفتم گفتن طبیعیه",
        "خلاصه فروختمش", "سرعت کپیش بالای صده", "بی نظیره", "بهترین خریدی که میتونستم بکنم",
        "توصیه میکنم عزیزان", "مصارف خونگی", "قیمتش بالاست", "قابل مقایسه نیست",
        "اولین تجربه گجت پوشیدنی بود", "کاملا راضی بودم تا الان", "ممکنه خش بیفته", "گلس بندازید",
        "نسبت به قیمتش محصول با کیفیتی رو دریافت میکنید", "با هم متفاوتن", "اورجینال بودن این عطر شک نکنین",
        "اصالت", "قیمت عالی ای داره", "کیفیت عالی به همچنین", "بسیار راضی کننده ای بود",
        "عدم وجود", "قطع و وصل میشه", "آزار دهنده می باشد", "مشکل بیشتر میشه", "امیدوارم گارانتی برام تعویض بکنه",
        "در کل توصیه نمی کنم بگیرید", "اصلا تأثیری نداشت", "مایوس میکنه", "بوی پلاستیک به طور کامل",
        "تاثیر زیادی روی طعم چای نمیذاره", "خیلی حساس باشید متوجه تفاوت خواهید شد", "اذیتتون نمیکنه",
        "کیفیت ساخت امتیاز پایینی رو دادم", "خوش ساختی اصلا خوش ساخت نیست", "پیشمون نیستم", "احساس خوبی ندارم",
        "این محصول گزینه خوبی نیست", "بهتره دنبال کتری با بدنه استیل اما با همین ساختار و شکل بگردید",
        "دم کردن چای با آب بر روی کتری خیلی بهتر از قرار دادن قوری روی گرم کن به صورت مستقیم هست",
        "توری یدک داشت", "پاره شد که مجبور شدم ببرم خدمات درستش کنند", "خدماتشون هم واقعا پیگیر و پاسخگو بودند",
        "متاسفانه عمر مفید این ماشین کم هست", "گیر میکنه", "هیچیک از دکمه ها کار نمیکنه",
        "متاسفانه", "بر خلاف نظر بعضی از دارندگان این محصول", "اصلا برای دیوار استفاده نکنید" # از کامنت‌های منفی نمونه
     ]
    for phrase in suspicious_phrases_fake:
        if phrase in comment_text:
            is_fake_score += 1.5

    # Hypothetical Rule 4: Inconsistency between numeric rating and textual sentiment (not applicable in this dataset)
        if (rating == 1 and sentiment_label == "positive") or (rating == 5 and sentiment_label == "negative"):
           is_fake_score += 2

    
    if is_fake_score >= 2.5:
        return 1, "Fake" 
    else:
        return 0, "Real"  

print("\nAdding estimated fake/real labels (using a dummy detector model)...")

df[['is_fake', 'is_fake_text']] = df.apply(
    lambda row: pd.Series(dummy_fake_review_detector(row['cleaned_comment'], row['sentiment_label'], row['rating'])),
    axis=1
)

print("DataFrame with estimated fake/real labels (first 5 rows):")
print(df[['comment', 'cleaned_comment', 'sentiment_label', 'rating', 'is_fake', 'is_fake_text']].head())
print("\n--- Summary of Real vs. Fake Comments ---")

fake_real_counts = df['is_fake_text'].value_counts()


print(fake_real_counts)

output_file_path = 'processed_comments_with_labels.json'
final_json_output = {"result": df.to_dict(orient='records')}

try:
    with open(output_file_path, 'w', encoding='utf-8') as f:
        json.dump(final_json_output, f, ensure_ascii=False, indent=4)
    print(f"\nProcessed data saved successfully to '{output_file_path}'.")
except Exception as e:
    print(f"Error saving processed data to JSON file: {e}")

csv_output_file_path = 'processed_comments_with_labels.csv'
try:
    df.to_csv(csv_output_file_path, index=False, encoding='utf-8-sig')
    print(f"Processed data also saved to '{csv_output_file_path}'.")
except Exception as e:
    print(f"Error saving processed data to CSV file: {e}")