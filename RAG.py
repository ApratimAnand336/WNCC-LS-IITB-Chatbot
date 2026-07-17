from pathlib import Path
from PyPDF2 import PdfReader
import google
import google.generativeai as genai
import streamlit as st
import torch
import numpy as np
import faiss
import textwrap
from transformers import pipeline
from huggingface_hub import login
print("starting")

base_dir = Path(__file__).resolve().parent
docs_dir = base_dir / "docs"
docs = [str(path) for path in sorted(docs_dir.glob("*.pdf"))]

if not docs:
    raise FileNotFoundError(f"No PDF files found in {docs_dir}. Please place your PDFs inside the docs folder.")

doc=[]
for j in range(len(docs)):
  reader=PdfReader(docs[j])
  for i in range(len(reader.pages)):
    doc.append(reader.pages[i].extract_text())


# please put your own api key here...
HF_TOKEN = ""   # <-- paste your token here
login(HF_TOKEN)


print('Setup complete!')
print(f'Device: {"GPU" if torch.cuda.is_available() else "CPU"}')


print('Loading embedding model...')
EMBED_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
embedder = pipeline(
    'feature-extraction',
    model=EMBED_MODEL,
    tokenizer=EMBED_MODEL,
    device=-1,   # -1 = CPU; change to 0 for GPU if available
)
EMBED_DIM = 384
print(f'Embedding model loaded. Output dim: {EMBED_DIM}')
def embed(text):
  # so here we will pass the tet to the embedder and expect a list of tokens or something
  # return embedder(text)
  # okay so it gives a dim of 1,seqlen,hidden dim based on model, our model gives 384dim
  # we will take just one embedding for the whole text, ie. mean of all tokens
  embedding=embedder(text)[0]
  embedding= np.array(embedding,dtype=np.float32).mean(axis=0) #okay now we got the 384 dim embedding
  return embedding

def chunk(documents,chunk_size=0,overlap_size=0):
  # input is the lsi of str
  # output is a list of overlapping chunks
  out=[]
  # so take i after every chunk_size-overlap, and extract upto i,i+chunk
  for doc in documents:
    for i in range(0,len(doc),chunk_size-overlap_size):
      if(i+chunk_size<len(doc)):
        chunk=doc[i:i+chunk_size].strip()
      else:
        chunk=doc[i:].strip()
      if chunk:
        out.append(chunk)
  return out


# now we have to amek a dattabase
def database(chunks):
  embeded=[]
  for chunk in chunks:
    embeded.append(embed(chunk))
  embeded=np.array(embeded,dtype=np.float32)
  faiss.normalize_L2(embeded)
  index=faiss.IndexFlatIP(EMBED_DIM)
  index.add(embeded)
  return(index,embeded)


def retreive(ques,index,chunks,k):
  query_vec=embed(ques)
  query_vec=query_vec.reshape(1,-1)
  # its already in float32 as embed text returns that type of narray

  faiss.normalize_L2(query_vec)
  scores,indices=index.search(query_vec,k)
  return [(chunks[idx],float(score)) for idx,score in zip(indices[0],scores[0])]

# parameters
# since it was asked to use some free api service so i used the google ai studios api key. While trying to run this locally please put your own api

API_KEY=""
genai.configure(api_key=API_KEY)
model = genai.GenerativeModel("gemini-3.5-flash")

def api_call(query):
  resp=model.generate_content(query)
  return resp.text

def prompt(ques,chunks):
  prompt=f"Answer the question using only the context below.\nIf the answer is not in the context, say "+"I don't know"+".\n\nContext:\n"
  for i,(chunk,score) in enumerate(chunks):
    prompt+=f"[Source {i+1}]\n{chunk}\n\n"

  prompt+=f"Question: {ques}\nAnswer:"
  return prompt


def rag(ques,chunks,index,k):
  ret=retreive(ques,index,chunks,k)
  prompt_text=prompt(ques,ret)
  return api_call(prompt_text)

def main(doc):
  # chunks=chunk(doc,chunk_size=500,overlap_size=50)
  # index,embeded=database(chunks)
  # print(f"chunks ready! Length is {len(chunks)}")

  # now the main loop
  print("WELCOME TO IITB ASSISTANT")
  print("write your question/ else write quit")
  while(True):
    ques=input("You: ").strip()
    if ques=='':
      continue
    elif ques.lower()=='quit' or ques.lower()=='exit':
      print("Bot: Goodbye!")
      break
    else:
      print("Bot: Thinking...")
      answer=rag(ques,chunks,index,3)
      print(f"Bot: {answer}")
      print()




chunks=chunk(doc,chunk_size=500,overlap_size=50)
index,embeded=database(chunks)
print(f"chunks ready! Length is {len(chunks)}")

# main(doc)

st.title("IITB assistant!", text_alignment="center")
st.markdown(
    '<h3 style="color: orange;">This is an IITB specialist academic assistant which can help you with your academic doubts</h3>',
    unsafe_allow_html=True,
)
st.markdown("### Go ahead and start you chat!")

if "messages" not in st.session_state:
    st.session_state.messages=[]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
# with st.chat_message("assistant"):
#       st.markdown("Welcome to the chatbot!")
query=st.chat_input("Enter the prompt")
if query:
    st.chat_message("user").markdown(query)
    st.session_state.messages.append(
        {"role":"user",
         "content":query}
    )
    
    # now we have the pompt like before, just have to integrate the rag pipeeline here
    query=query.strip()
    answer=rag(query,chunks,index,3)
    with st.chat_message("assistant"):
        st.markdown(answer)

    st.session_state.messages.append(
        {"role":"assistant",
         "content":answer}
    )