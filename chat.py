import random
import json
import torch
from model import NeuralNet
from nltk_utils import bag_of_words,tokenize




device = torch.device('cuda' if torch.cuda.is_available() else'cpu')

with open('Crop_Dataset_with_Tags.json' ,'r') as f:
    agriculture = json.load(f)

FILE = "data.path"
data =torch.load(FILE)

input_size = data["input_size"]
hidden_size = data["hidden_size"]
output_size =data["output_size"]
all_words = data["all_words"]
tags= data["tags"]
model_state =data["model_state"]

model =NeuralNet(input_size,hidden_size,output_size).to(device)
model.load_state_dict(model_state)
model.eval()

bot_name = "agriculture"
print("Lets chat: type 'quit' to exist")
while True:
    sentence = input('you:')
    if sentence == "quit":
        break
    

    sentence_tokens = tokenize(sentence)
    X = bag_of_words(sentence_tokens, all_words)
    X = X.reshape(1, X.shape[0])
    X = torch.from_numpy(X).to(device).float()

    
    output = model(X)
    _, predicted = torch.max(output, dim=1)
    tag = tags[predicted.item()]

    
    probs = torch.softmax(output, dim=1)
    prob = probs[0][predicted.item()]

    if prob.item() > 0.5:
        for intent in agriculture["intents"]:
            if tag == intent["tag"]:
                
                best_match = None
                best_score = 0
                for pattern in intent["patterns"]:
                    match_score = sum(1 for word in sentence_tokens if word in tokenize(pattern))
                    if match_score > best_score:
                        best_score = match_score
                        best_match = pattern

                
                response_index = intent["patterns"].index(best_match) if best_match else 0
                print(f"{bot_name}: {intent['responses'][response_index]}")
                break
    else:
        print(f"{bot_name}: I do not understand. Can you please ask your question in more detail?")
