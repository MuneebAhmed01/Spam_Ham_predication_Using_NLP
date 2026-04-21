import re
import nltk
import string


nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

ENGLISH_STOPWORDS = set(stopwords.words("english"))


stemmer = PorterStemmer()


def basic_clean(text: str) -> str:

    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", "", text)       # remove numbers
    text = re.sub(r"\s+", " ", text).strip()
    return text

def full_clean(text: str) -> str:
    text = text.lower()


    if re.search(r"http\S+|www\S+|click here|verify|suspend|urgent|winner|free|prize|claim|lost access", text):
        text = text + " contains_link_or_urgency"

    if re.search(r"http\S+|www\S+", text):
        text = text + " has_url has_url has_url"


    text = re.sub(r"http\S+|www\S+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    tokens = text.split()
    tokens = [word for word in tokens if word not in ENGLISH_STOPWORDS and len(word) > 2]
    tokens = [stemmer.stem(word) for word in tokens]

    return " ".join(tokens)

if __name__ == "__main__":

    sample = "WINNER!! You have been selected as the LUCKY winner. Call 9876 now! Click http://win.fake.com"
    print("Original :", sample)
    print("Basic    :", basic_clean(sample))
    print("Full     :", full_clean(sample))