# offshorePeer

Offshore exposure of Brazilian equity funds, from public CVM holdings data.

- `base_mapper.py`: maps each foreign holding (BDRs and "Invest. Ext." lines) to ticker, country and sector using `mapping.json`.
- `graph_maker.py`: Plotly charts per fund and per ticker, and performance against offshore allocation.
- `streamlit_dashboard.py`: dashboard over the mapped file.

## Run

```
pip install -r requirements.txt
streamlit run streamlit_dashboard.py
```
