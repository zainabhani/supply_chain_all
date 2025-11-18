# Question Routing Debug Analysis

## Issue: Questions About Peak Sales Periods Not Being Answered

### Problem Flow

1. **User asks:** "What are the peak sales periods?"
2. **Streamlit `detect_query_intent()`** (line 201-258):
   - Doesn't match 'visualization' (no chart keywords)
   - Doesn't match 'analytics_toolkit' (no stats/correlation keywords)
   - Doesn't match 'forecast' (no temporal/prediction keywords)
   - Returns: **'general'** (line 258)

3. **Streamlit routing** (line 692-699):
   - Intent is 'general'
   - Shows help message instead of routing to LLM
   - **❌ Question never reaches the LLM**

4. **Backend has capability** (`simplified_forecast_agent.py`):
   - `_answer_question()` method (line 1534) uses RAG + LLM
   - `ask_question()` routes to `_answer_question()` when intent is 'question'
   - **✅ Backend can answer, but Streamlit doesn't call it**

---

## Root Cause

**Streamlit doesn't route 'general' questions to the `/api/v1/chat` endpoint.**

The Streamlit frontend only handles:
- `analytics_toolkit` → Analytics API
- `visualization` → Visualization API  
- `forecast` → Forecast API
- `general` → **Just shows help message** ❌

---

## Solution

Add a route in Streamlit to send 'general' questions to `/api/v1/chat`:

```python
# Route 4: General Questions → LLM Chat
elif intent == 'general':
    with st.spinner("🤔 Thinking..."):
        result = api_request("POST", "/api/v1/chat", {
            "session_id": st.session_state.session_id,
            "message": prompt
        })
        
        if result and result.get("response"):
            response = result["response"]
            st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})
        else:
            response = f"❌ Error: {result.get('error', 'Unknown error')}"
            st.error(response)
            st.session_state.messages.append({"role": "assistant", "content": response})
```

---

## Backend Flow (Already Works)

1. `/api/v1/chat` endpoint receives message
2. Calls `agent.ask_question(request.message)`
3. `ask_question()` detects intent via `_detect_intent()`
4. If intent is 'question', routes to `_answer_question()`
5. `_answer_question()` uses RAG + LLM to answer
6. Returns response

**The backend is ready - we just need to connect Streamlit to it!**

