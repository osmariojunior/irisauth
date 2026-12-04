"""Script do Streamlit: ponto de entrada da interface do protótipo.

Não importe este módulo: ele é executado pelo Streamlit a cada interação. Inicie com

    python -m irisauth.app --config configs/smoke.yaml

ou, diretamente,

    streamlit run src/irisauth/app/main.py -- --config configs/smoke.yaml

Toda a lógica está em ``irisauth.app.ui`` e nos módulos que ele usa.
"""
from irisauth.app.ui import run

run()
