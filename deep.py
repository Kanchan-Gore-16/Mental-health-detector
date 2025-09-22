import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
import nltk
from nltk.corpus import stopwords
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AdamW
import os

# Clear GPU memory
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# Set random seed
torch.manual_seed(42)

# Download NLTK stopwords
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# Print current working directory
print(f"Current working directory: {os.getcwd()}")

# Step 1: Load and preprocess data
def preprocess_data(file_path=r'C:\Users\KANCHAN GORE\Desktop\seminar\final_dataset\final_complete_dataset2.csv'):
    try:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File '{file_path}' does not exist. Please verify the path or re-run preprocessing.")
        df = pd.read_csv(file_path)
        print(f"Successfully loaded {file_path}")
        print(f"Columns in dataset: {df.columns.tolist()}")
        
        if 'text' not in df.columns or 'label' not in df.columns:
            raise ValueError("Dataset must contain 'text' and 'label' columns.")
        
        df['text'] = df['text'].astype(str).str.lower()
        df['text'] = df['text'].apply(lambda x: ' '.join([w for w in x.split() if w not in stop_words]))
        
        le = LabelEncoder()
        df['label'] = le.fit_transform(df['label'])
        print(f"Encoded labels: {list(le.classes_)}")
        
        train_df, temp_df = train_test_split(df, test_size=0.2, stratify=df['label'], random_state=42)
        val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df['label'], random_state=42)
        
        return train_df, val_df, test_df, le
    except Exception as e:
        print(f"Error in preprocess_data: {str(e)}")
        print("Please ensure 'final_complete_dataset2.csv' exists.")
        print("Check files with:")
        print("import os")
        print(r"print(os.listdir(r'C:\Users\KANCHAN GORE\Desktop\seminar\final_dataset'))")
        return None, None, None, None

# Custom Dataset
class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts.iloc[idx]
        encoding = self.tokenizer(text, padding='max_length', truncation=True, max_length=self.max_len, return_tensors='pt')
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(self.labels.iloc[idx], dtype=torch.long)
        }

# Step 2: Training and evaluation functions
def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0
    for batch in loader:
        optimizer.zero_grad()
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        outputs = model(input_ids, attention_mask=attention_mask).logits
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def evaluate(model, loader):
    model.eval()
    predictions, true_labels = [], []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            outputs = model(input_ids, attention_mask=attention_mask).logits
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            predictions.extend(preds)
            true_labels.extend(labels.cpu().numpy())
    return predictions, true_labels

# Step 3: Initialize data, tokenizer, and model
train_df, val_df, test_df, le = preprocess_data()
if train_df is None or le is None:
    print("Exiting due to data loading failure. Please fix the file path issue.")
    exit()

tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
model = AutoModelForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=len(le.classes_))

# Create DataLoaders
train_dataset = TextDataset(train_df['text'], train_df['label'], tokenizer)
val_dataset = TextDataset(val_df['text'], val_df['label'], tokenizer)
test_dataset = TextDataset(test_df['text'], test_df['label'], tokenizer)

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=8)
test_loader = DataLoader(test_dataset, batch_size=8)

# Step 4: Training setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
optimizer = AdamW(model.parameters(), lr=2e-5)
criterion = torch.nn.CrossEntropyLoss()

# Step 5: Train the model
epochs = 3
for epoch in range(epochs):
    train_loss = train_epoch(model, train_loader, optimizer, criterion)
    val_preds, val_true = evaluate(model, val_loader)
    val_report = classification_report(val_true, val_preds, target_names=le.classes_, output_dict=True)
    print(f'Epoch {epoch+1}: Train Loss = {train_loss:.4f}')
    print(f'Validation Metrics: {val_report["macro avg"]}')

# Step 6: Test the model
test_preds, test_true = evaluate(model, test_loader)
print('\nTest Classification Report:')
print(classification_report(test_true, test_preds, target_names=le.classes_))