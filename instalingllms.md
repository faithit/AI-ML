# Verify that ollama is installed
ollama --version
# show downloaded models
ollama list
# run a model
ollama run llama3.2
# download a  model
ollama pull llama3.2
# stop a model
ollama stop llama3.2
# delete a model
ollam rm llama3.2 
# ollama runs a local API usually at
http://localhost:11434