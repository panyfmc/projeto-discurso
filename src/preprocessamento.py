import re

def filtros(texto):
    texto = str(texto)
    texto = re.sub(r'@\w+', ' ', texto) #remove @ user do modelo
    texto = re.sub(r'\s+', ' ', texto) #substitui excessos de espaco por apenas um
    return texto.strip()

