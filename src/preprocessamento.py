import re

def remover_user(texto):
    texto = str(texto)
    texto = re.sub(r'@\w+', ' ', texto)
    #texto = re.sub(r'\d+', ' ', texto)
    texto = re.sub(r'\s+', ' ', texto)
    return texto.strip()

