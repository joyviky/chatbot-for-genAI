import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, Any

try:
    from transformers import pipeline
except Exception:
    pipeline = None


class FinanceChatbot:
    def __init__(self):
        self.initialize_session_state()
        self.asr_pipe = None  # IBM Granite ASR pipeline

    def initialize_session_state(self):
        if 'chat_history' not in st.session_state:
            st.session_state.chat_history = []
        if 'user_profile' not in st.session_state:
            st.session_state.user_profile = {}
        if 'financial_data' not in st.session_state:
            st.session_state.financial_data = {}
        if 'hf_model' not in st.session_state:
            st.session_state.hf_model = None

    def setup_ai_models(self, use_hf=True, use_asr=True):
        if use_hf and pipeline:
            try:
                if not st.session_state.hf_model:
                    st.session_state.hf_model = pipeline(
                        "text-generation",
                        model="microsoft/DialoGPT-medium",
                        return_full_text=False
                    )
            except Exception as e:
                st.warning(f"HuggingFace model not available: {e}")

        if use_asr and pipeline and not self.asr_pipe:
            try:
                self.asr_pipe = pipeline(
                    "automatic-speech-recognition",
                    model="ibm-granite/granite-speech-3.3-8b"
                )
            except Exception as e:
                st.warning(f"IBM Granite ASR model not available: {e}")
                self.asr_pipe = None

    def transcribe_audio(self, audio_bytes) -> str:
        if not self.asr_pipe:
            return None
        try:
            result = self.asr_pipe(audio_bytes)
            return result.get('text', '')
        except Exception:
            return None

    def get_hf_response(self, message: str) -> str:
        hf = st.session_state.get('hf_model')
        if not hf:
            return self.get_fallback_response(message)
        try:
            resp = hf(message, max_length=120, num_return_sequences=1)
            if isinstance(resp, list) and len(resp) > 0:
                first = resp[0]
                if isinstance(first, dict) and 'generated_text' in first:
                    return first['generated_text']
                if isinstance(first, str):
                    return first
            if isinstance(resp, str):
                return resp
            return self.get_fallback_response(message)
        except Exception:
            return self.get_fallback_response(message)

    def get_granite_analysis(self, financial_data: Dict[str, Any]) -> str:
        insights = []
        if 'income' in financial_data and 'expenses' in financial_data and financial_data['income'] > 0:
            savings_rate = (financial_data['income'] - financial_data['expenses']) / financial_data['income'] * 100
            if savings_rate < 10:
                insights.append("💡 Neenga konjam adhiga save pannunga, at least 10–20% income save pannunga.")
            elif savings_rate > 30:
                insights.append("🎉 Super savings rate! Investments diversify panna parunga.")
        if 'debt' in financial_data and financial_data['debt'] > 0:
            insights.append("⚠️ Debt reduce panna focus pannunga (avalanche/snowball method).")
        return " ".join(insights) if insights else "Continue panna unga finance track panradhu!"

    def get_fallback_response(self, message: str) -> str:
        message_lower = message.lower()
        if any(word in message_lower for word in ['save', 'saving', 'emergency']):
            return ("💰 **Savings Tips:**\n"
                    "• Emergency fund save pannunga (3–6 months expenses)\n"
                    "• Direct deposit la automate panna nalla irukkum\n"
                    "• High yield savings account use pannunga\n"
                    "• 50/30/20 rule follow pannunga")
        elif any(word in message_lower for word in ['invest', 'investment', 'stocks', 'portfolio']):
            return ("📈 **Investment Guidance:**\n"
                    "• Diversified index funds la start pannunga\n"
                    "• Risk tolerance & time horizon consider pannunga\n"
                    "• Dollar-cost averaging safer\n"
                    "• Portfolio yearly rebalance pannunga\n"
                    "• Market low/high la panic agatheenga")
        elif any(word in message_lower for word in ['tax', 'taxes', 'deduction', 'ira']):
            return ("🧾 **Tax Optimization:**\n"
                    "• Retirement contributions maximum pannunga\n"
                    "• Tax advantage accounts use pannunga\n"
                    "• Deductible expenses throughout year track pannunga\n"
                    "• Complex case la tax professional kitta kelunga")
        elif any(word in message_lower for word in ['budget', 'budgeting', 'expenses']):
            return ("📊 **Budgeting Strategy:**\n"
                    "• Income/expenses ellam track pannunga\n"
                    "• Envelope method use pannunga\n"
                    "• Monthly review pannitu adjust pannunga\n"
                    "• Unnecessary subscription cut pannunga\n"
                    "• Irregular expenses ku plan pannunga")
        else:
            return ("👋 Naan unga finance questions ku help panna ready ah irukken! Neenga ennala ketkalaam:\n"
                    "• Savings strategies & emergency fund\n"
                    "• Investment planning & portfolio advice\n"
                    "• Tax optimization & retirement planning\n"
                    "• Budgeting & expense tracking\n"
                    "• Debt management & payoff tips")

    def calculate_financial_metrics(self, data: Dict[str, Any]) -> Dict[str, Any]:
        metrics = {}
        if 'income' in data and 'expenses' in data and data['income'] > 0:
            metrics['savings_rate'] = ((data['income'] - data['expenses']) / data['income']) * 100
            metrics['monthly_surplus'] = data['income'] - data['expenses']
        if 'debt' in data and 'income' in data and data['income'] > 0:
            metrics['debt_to_income'] = (data['debt'] / (data['income'] * 12)) * 100
        if 'emergency_fund' in data and 'expenses' in data and data['expenses'] > 0:
            metrics['emergency_months'] = data['emergency_fund'] / data['expenses']
        return metrics

    def generate_financial_chart(self, chart_type: str, data: Dict[str, Any]):
        if chart_type == "savings_projection":
            months = list(range(1, 13))
            monthly_savings = data.get('monthly_savings', 500)
            cumulative_savings = [monthly_savings * month for month in months]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=months, y=cumulative_savings, mode='lines+markers', name='Projected Savings'))
            fig.update_layout(title="12-Month Savings Projection", xaxis_title="Month", yaxis_title="Cumulative Savings ($)", template="plotly_white")
            return fig
        elif chart_type == "expense_breakdown":
            categories = data.get('categories', ['Housing', 'Food', 'Transportation', 'Entertainment', 'Other'])
            amounts = data.get('amounts', [1200, 400, 300, 200, 300])
            fig = px.pie(values=amounts, names=categories, title="Monthly Expense Breakdown")
            return fig
        elif chart_type == "debt_payoff":
            if 'debt_balance' in data and 'monthly_payment' in data:
                balance = data['debt_balance']
                payment = data['monthly_payment']
                interest_rate = data.get('interest_rate', 0.18) / 12
                months = []
                balances = []
                month = 0
                while balance > 0 and month < 360:
                    month += 1
                    interest = balance * interest_rate
                    principal = payment - interest
                    if principal <= 0:
                        break
                    balance = max(0, balance - principal)
                    months.append(month)
                    balances.append(balance)
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=months, y=balances, mode='lines+markers', name='Debt Balance'))
                fig.update_layout(title="Debt Payoff Timeline", xaxis_title="Month", yaxis_title="Remaining Balance ($)", template="plotly_white")
                return fig
        return None


def main():
    st.set_page_config(page_title="Personal Finance Chatbot", page_icon="💰", layout="wide", initial_sidebar_state="expanded")
    chatbot = FinanceChatbot()
    chatbot.setup_ai_models(use_hf=True, use_asr=True)
    st.title("💰 Personal Finance Chatbot with Voice Input")
    st.subheader("Ask by typing or uploading audio")
    with st.sidebar:
        st.header("👤 Financial Profile")
        with st.form("financial_profile"):
            monthly_income = st.number_input("Monthly Income ($)", value=5000.0, min_value=0.0)
            monthly_expenses = st.number_input("Monthly Expenses ($)", value=3500.0, min_value=0.0)
            current_savings = st.number_input("Current Savings ($)", value=10000.0, min_value=0.0)
            debt_balance = st.number_input("Total Debt ($)", value=15000.0, min_value=0.0)
            age = st.slider("Age", 18, 80, 30)
            risk_tolerance = st.selectbox("Risk Tolerance", ["Conservative", "Moderate", "Aggressive"])
            if st.form_submit_button("Update Profile"):
                st.session_state.user_profile = {
                    'income': monthly_income,
                    'expenses': monthly_expenses,
                    'savings': current_savings,
                    'debt': debt_balance,
                    'age': age,
                    'risk_tolerance': risk_tolerance
                }
                st.success("Profile updated!")
        if st.session_state.user_profile:
            st.header("📊 Financial Health")
            metrics = chatbot.calculate_financial_metrics(st.session_state.user_profile)
            if 'savings_rate' in metrics:
                st.metric("Savings Rate", f"{metrics['savings_rate']:.1f}%")
            if 'debt_to_income' in metrics:
                st.metric("Debt-to-Income", f"{metrics['debt_to_income']:.1f}%")
    col1, col2 = st.columns([2, 1])
    with col1:
        st.header("💬 Chat with Your Finance Assistant (Text or Audio)")
        if st.session_state.chat_history:
            for user_msg, bot_msg in st.session_state.chat_history:
                with st.container():
                    st.write(f"**You:** {user_msg}")
                    st.write(f"**Assistant:** {bot_msg}")
                    st.markdown("---")
        with st.form("chat_form", clear_on_submit=True):
            input_option = st.radio("Choose input type:", ["Text Input", "Audio Upload"])
            user_text = ""
            if input_option == "Text Input":
                user_text = st.text_area("Ask about savings, investments, taxes, or budgeting:", placeholder="e.g., How much should I save for retirement?", height=100)
            else:
                audio_file = st.file_uploader("Upload voice message (wav, mp3, ogg):", type=['wav', 'mp3', 'ogg'])
                if audio_file is not None:
                    audio_bytes = audio_file.read()
                    with st.spinner("Transcribing audio..."):
                        transcribed_text = chatbot.transcribe_audio(audio_bytes)
                        if transcribed_text:
                            st.write(f"Transcribed Text: {transcribed_text}")
                            user_text = transcribed_text
                        else:
                            st.error("Sorry, transcription failed. Please try again or use text input.")
            submit_chat = st.form_submit_button("Send 💬")
            if submit_chat and user_text:
                with st.spinner("Thinking..."):
                    if st.session_state.user_profile:
                        granite_insights = chatbot.get_granite_analysis(st.session_state.user_profile)
                    else:
                        granite_insights = ""
                    response = chatbot.get_hf_response(user_text)
                    if granite_insights:
                        response += "\n\n**Personalized Insights:** " + granite_insights
                    st.session_state.chat_history.append((user_text, response))
                    st.experimental_rerun()
    with col2:
        st.header("📈 Financial Tools")
        with st.expander("💰 Savings Calculator"):
            target_amount = st.number_input("Target Amount ($)", value=10000.0)
            monthly_contribution = st.number_input("Monthly Contribution ($)", value=500.0)
            annual_rate = st.number_input("Annual Interest Rate (%)", value=5.0) / 100.0
            if monthly_contribution > 0:
                if annual_rate > 0:
                    monthly_rate = annual_rate / 12
                    try:
                        months_needed = np.log(1 + (target_amount * monthly_rate) / monthly_contribution) / np.log(1 + monthly_rate)
                    except Exception:
                        months_needed = target_amount / monthly_contribution
                else:
                    months_needed = target_amount / monthly_contribution
                st.success(f"Time to reach goal: {months_needed:.1f} months")
        with st.expander("🏠 Debt Payoff Calculator"):
            debt_amount = st.number_input("Debt Balance ($)", value=5000.0, key="debt_calc")
            min_payment = st.number_input("Monthly Payment ($)", value=200.0, key="payment_calc")
            apr = st.number_input("APR (%)", value=18.0, key="apr_calc") / 100.0
            if debt_amount > 0 and min_payment > 0:
                monthly_rate = apr / 12
                if min_payment > debt_amount * monthly_rate:
                    months = -np.log(1 - (debt_amount * monthly_rate) / min_payment) / np.log(1 + monthly_rate)
                    total_interest = (min_payment * months) - debt_amount
                    st.success(f"Payoff time: {months:.1f} months")
                    st.info(f"Total interest: ${total_interest:.2f}")
                else:
                    st.error("Payment too low to cover interest!")
        st.header("📊 Visualizations")
        chart_type = st.selectbox("Select Chart Type", ["Savings Projection", "Expense Breakdown", "Debt Payoff Timeline"])
        if st.button("Generate Chart"):
            chart_data = {}
            if chart_type == "Savings Projection":
                income = st.session_state.user_profile.get('income', 5000.0)
                expenses = st.session_state.user_profile.get('expenses', 3500.0)
                chart_data['monthly_savings'] = max(0.0, income - expenses)
                fig = chatbot.generate_financial_chart("savings_projection", chart_data)
            elif chart_type == "Expense Breakdown":
                chart_data = {'categories': ['Housing', 'Food', 'Transportation', 'Entertainment', 'Savings'], 'amounts': [1500, 600, 400, 300, 700]}
                fig = chatbot.generate_financial_chart("expense_breakdown", chart_data)
            else:
                chart_data = {'debt_balance': st.session_state.user_profile.get('debt', 10000.0), 'monthly_payment': 500.0, 'interest_rate': 0.18}
                fig = chatbot.generate_financial_chart("debt_payoff", chart_data)
            if fig:
                st.plotly_chart(fig, use_container_width=True)
    st.markdown("---")
    st.markdown("### 💡 Quick Tips")
    tips_col1, tips_col2, tips_col3 = st.columns(3)
    with tips_col1:
        st.info("**Emergency Fund**\n3-6 months expenses save pannunga")
    with tips_col2:
        st.info("**Invest Early**\nMarket la early start panna romba useful")
    with tips_col3:
        st.info("**Automate Finances**\nAuto transfers & payments set pannidunga")


if __name__ == "__main__":
    main()
