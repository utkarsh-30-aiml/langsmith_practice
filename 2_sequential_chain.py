from langchain_ollama import ChatOllama
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os


os.environ['LANGSMITH_PROJECT'] = 'sequencial-chatbot'

load_dotenv()

prompt1 = PromptTemplate(
    template='Generate a detailed report on {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template='Generate a 5 pointer summary from the following text \n {text}',
    input_variables=['text']
)

model1 = ChatOllama(model="llama3.2:3b")
model2 = ChatOllama(model="phi3:latest")

parser = StrOutputParser()

chain = prompt1 | model1 | parser | prompt2 | model2 | parser

config={
    'tags': ['sequential-chain', 'ollama', 'summarization'],
    'metadata' : {'model1': 'llama3.2:3b', 'model2': 'phi3:latest'}

}

result = chain.invoke({'topic': 'Unemployment in India'},config)

print(result)
