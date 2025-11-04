import re
import string

user_input = input('Enter the Query : ')
print(user_input)


def pre_processing(user_comand):
    # Converting to Lower Case
    lower_case = user_comand.lower()

    # Handling Contraction 
    import contractions
    contracted_text = contractions.fix(lower_case)
    print(f"Contacted Text : {contracted_text}")

    # Removal of Punctuation Mark
    text= contracted_text.translate(str.maketrans('','',string.punctuation))
    print(f"Text Without Punctuation is : {text}")

# Removing Of Numbers From Text
    text = re.sub(r'\d+','',text)
    print(f"Text without Numbers : {text}")

    
    # Tokenization Of Text
    from nltk import word_tokenize
    tokenized_text = word_tokenize(text)
    print(f"Tokenized Text : {tokenized_text}")

    # Spell Checking 

    from spellchecker import SpellChecker  
    spell = SpellChecker()

    corrected_text = [spell.correction(word) for word in tokenized_text]
    print(f"Corrected Spells : {corrected_text}")

    # Stemming And Lemmatizaton

    from nltk.stem import SnowballStemmer,WordNetLemmatizer
    stemmer = SnowballStemmer('english')

    stemmed_words = [stemmer.stem(words) for words in corrected_text]
    print(f"Stemmed Words Are : {stemmed_words}")

    lematizer = WordNetLemmatizer()
    # POS Tagging 
    from nltk import pos_tag
    tagged_words = pos_tag(corrected_text)
    lemmatized = [lematizer.lemmatize(words,pos='v' if tags.startswith('v') else 'n')for words , tags in tagged_words]
    print(f"Lemmatized Sentence : {lemmatized}")

    # Removal Of Stop words
    from nltk.corpus import stopwords

    # Load NLTK stop words
    stop_words = set(stopwords.words("english"))

    # Define important words to keep
    important_words = {
    "not", "no", "nor", "never", "none", "n't","are",
    "who", "what", "where", "when", "why", "how", "which", "whom", "whose",
    "very", "too", "so", "just", "only", "really", "much", "more", "most", "enough",
    "if", "then", "because", "although", "though", "while", "but", "yet",
    "i", "you", "he", "she", "we", "they", "me", "him", "her", "us", "them",
    "can", "could", "should", "would", "might", "must", "may", "shall", "will",
    "this", "that", "these", "those", "all", "some", "any", "each", "every","there","do","down",'at'
    }

# Final customized stop word list
    custom_stop_words = stop_words - important_words

# Now filter
    filtered_text = [tok for tok in lemmatized if tok.lower() not in custom_stop_words]
    print(f"Filtered Text: {filtered_text}")

    # Remove duplicates but preserve order
    filtered_text = list(dict.fromkeys(filtered_text))
    joined_text = ' '.join(filtered_text)

    # Print as final sentence
    print("Final Cleaned Text:", joined_text)
    return joined_text

cleaned_text = pre_processing(user_input)


from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch

# Load pre-trained GPT-2 model and tokenizer
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2")
model.eval()  # Set to evaluation mode

# Your final preprocessed input (from your NLP pipeline)
# cleaned_input = "i can not believe they are going party at pm even though really important"

# Encode input text and generate response
input_ids = tokenizer.encode(cleaned_text, return_tensors='pt')

# Generate output (limit max length, stop at sentence end)
output = model.generate(
    input_ids,
    max_length=100,
    num_return_sequences=1,
    no_repeat_ngram_size=2,
    temperature=0.7,
    top_k=50,
    top_p=0.95,
    do_sample=True,
    pad_token_id=tokenizer.eos_token_id
)

# Decode and print output
generated_text = tokenizer.decode(output[0], skip_special_tokens=True)
print("\n🧠 GPT-2 Response:\n", generated_text)
