---
title: Beginner Setup for Custom Widgets
sidebar_position: 0
description: Step-by-step guidance for new developers to build their first Workspace widget with the Open Data Platform backend.
keywords:
  - Open Data Platform
  - Workspace
  - Custom Widgets
  - FastAPI
  - Data Connectors
  - Python setup
---

import HeadTitle from '@site/src/components/General/HeadTitle.tsx';

<HeadTitle title="Beginner Setup for Custom Widgets | OpenBB Workspace Docs" />

New users can create a simple Workspace widget by combining the Open Data Platform (ODP) backend with a lightweight FastAPI service. The outline below keeps the tooling minimal while matching what Workspace expects from a custom connector.

## Recommended tools

- **Editor**: Visual Studio Code with the Python extension offers linting, formatting, and debugging out of the box. PyCharm Community Edition is another option if you prefer an IDE-style layout.
- **Python environment**: Use a virtual environment so dependencies for your backend do not affect other projects.
- **Node.js**: Only needed if you plan to run the docs site locally; the backend example below runs with Python alone.

## 1. Create a project folder

Set up an isolated workspace for your backend code and install the API helper package.

```bash
mkdir my_workspace_backend
cd my_workspace_backend
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install fastapi uvicorn openbb-platform-api
```

## 2. Scaffold a minimal FastAPI app

This example exposes one endpoint that returns static data. Replace the placeholder data with values computed from your ODP pipelines when you are ready.

```python
# file: main.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="Workspace Beginner Backend",
    description="Starter API for OpenBB Workspace widgets",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://pro.openbb.co"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    return {"status": "ok"}

@app.get("/widgets.json")
async def widgets():
    return {
        "usd_jpy_score": {
            "name": "USD vs JPY strength",
            "description": "Displays a simple strength value for USD and JPY",
            "category": "Examples",
            "type": "markdown",
            "endpoint": "usd_jpy_score",
            "gridData": {"w": 12, "h": 4},
            "source": "Custom backend",
            "params": [],
        }
    }

@app.get("/usd_jpy_score")
async def usd_jpy_score():
    return "# USD/JPY strength\n- USD score: 72\n- JPY score: 45\n- Spread: 27"
```

## 3. Start the backend

Use the helper CLI to run your FastAPI app. Keep the terminal open while you work in Workspace.

```bash
openbb-api --app main:app --host 127.0.0.1 --port 6900
```

If you prefer to use Uvicorn directly, run `uvicorn main:app --host 127.0.0.1 --port 6900`.

## 4. Connect it to Workspace

1. Open **Data Connectors** in `pro.openbb.co`.
2. Select **Add Data** and enter `http://127.0.0.1:6900` as the URL.
3. Click **Test** to confirm the widgets are detected, then **Add** to save the connector.
4. In the Workspace canvas, click **Add Widget**. The "USD vs JPY strength" widget appears under the **Examples** category and renders the response from `/usd_jpy_score`.

## 5. Next steps

- Replace the static endpoint with data pulled from your ODP tables or models.
- Add more widgets by expanding the `widgets.json` response with additional entries.
- Use parameters in each widget definition to pass user input (see the widget parameters and configuration guides for supported fields).
- Keep one API process running per backend; restart it after code changes to refresh the connector in Workspace.
