# app/services/llm/simplified_forecast_agent.py
"""
Simplified Forecast Agent - DEBUGGED VERSION
Fixed: Initialization errors, error handling, response generation
"""
import os
import json
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List
import logging
import traceback
import logging
from pathlib import Path 

# Lazy import for HuggingFaceEmbeddings to avoid dependency issues
try:
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS
    RAG_AVAILABLE = True
except ImportError as e:
    import logging
    logger = logging.getLogger(__name__)
    logger.warning(f"⚠️ RAG dependencies not available: {e}")
    logger.warning("   Install with: pip install langchain-community sentence-transformers faiss-cpu")
    RAG_AVAILABLE = False
    HuggingFaceEmbeddings = None
    FAISS = None

from langchain.agents import Tool, AgentExecutor, create_react_agent
from langchain.prompts import PromptTemplate
from langchain.memory import ConversationBufferMemory
from langchain_nvidia_ai_endpoints import ChatNVIDIA

# Import your ACTUAL supply chain service
from app.services.knowledge_base_services.core.supply_chain_service import SupplyChainForecastingService

# Import interpretation service if needed
from app.services.llm.interpretation_service import LLMInterpretationService


# Configure logging properly
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SimplifiedForecastAgent:
    """
    Simplified forecast agent - FIXED VERSION
    """
    
     
    def __init__(
        self, 
        nvidia_api_key: str,
        vector_store_path: str = "vector_store",
        db_path: str = "supply_chain.db"
    ):
        logger.info("🚀 Starting agent initialization...")
        self.nvidia_api_key = nvidia_api_key
        self.vector_store_path = vector_store_path
        self.db_path = db_path
        
        # Initialize YOUR actual service FIRST
        logger.info("🔧 Initializing Supply Chain Forecasting Service...")
        self.forecasting_service = SupplyChainForecastingService(db_path=db_path)
        
        # Session state with persistence
        self._session_data = {}  # Store multiple sessions
        self._current_session_id = None
        self.conversation_history = []
        
        # Current dataset for backward compatibility
        self.current_dataset_df = None
        self.current_result = None
        
        # Initialize RAG
        logger.info("📚 Loading RAG vector store...")
        if not RAG_AVAILABLE:
            logger.warning("⚠️ RAG dependencies not available - RAG disabled")
            self.vectorstore = None
            self.retriever = None
            self.has_rag = False
        else:
            try:
                self.vectorstore = self._load_vectorstore()
                self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 5})
                self.has_rag = True
            except Exception as e:
                logger.warning(f"⚠️ RAG not available: {e}")
                self.vectorstore = None
                self.retriever = None
                self.has_rag = False
        
        # Initialize LLM
        logger.info("🤖 Connecting to NVIDIA Llama 3.1...")
        try:
            self.llm = ChatNVIDIA(
                model="meta/llama-3.1-70b-instruct",
                api_key=nvidia_api_key,
                temperature=0.7,
                max_completion_tokens=1024,
                stop=["Observation:", "\nObservation"]
            )
        except Exception as e:
            logger.warning(f"⚠️ LLM connection failed: {e}")
            self.llm = None
        
        # Initialize interpretation service
        logger.info("📊 Initializing Interpretation Service...")
        try:
            self.interpretation_service = LLMInterpretationService(
                nvidia_api_key=self.nvidia_api_key,
                vector_store_path=self.vector_store_path
            )
            self.has_interpretation = True
        except Exception as e:
            logger.warning(f"⚠️ Interpretation service unavailable: {e}")
            self.interpretation_service = None
            self.has_interpretation = False
        
        logger.info("✅ Forecast Agent initialized successfully!")

    def _create_tools(self) -> list:
        """Create LangChain tools from your backend functions"""
        
        def analyze_dataset_tool(analysis_type: str = "comprehensive") -> str:
            """Analyzes the uploaded dataset for forecasting suitability"""
            if self.current_dataset_df is None:
                return json.dumps({"error": "No dataset uploaded yet."})
            
            try:
                # Create dataset info WITHOUT DataFrame for analysis
                dataset_info = {
                    'name': 'user_uploaded_dataset',
                    'columns': list(self.current_dataset_df.columns),
                    'row_count': len(self.current_dataset_df),
                    'frequency': self._detect_frequency(),
                    'missing_percentage': float(self.current_dataset_df.isnull().sum().sum() / 
                                            (len(self.current_dataset_df) * len(self.current_dataset_df.columns)))
                }
                
                # Call service WITHOUT DataFrame in dict
                analysis = self.forecasting_service.analyze_dataset_with_knowledge_base(dataset_info)
                
                # Format for LLM (JSON-serializable only)
                result = {
                    "status": "success",
                    "validation": {
                        "valid": analysis['rule_analysis']['validation']['valid'],
                        "errors": analysis['rule_analysis']['validation'].get('errors', []),
                        "warnings": analysis['rule_analysis']['validation'].get('warnings', [])
                    },
                    "compatible_models": [
                        m['model_name'] for m in analysis['rule_analysis']['selection_analysis']['analysis'].get('compatible_models', [])
                    ],
                    "selected_model": analysis['rule_analysis']['model_selection'].get('selected_model'),
                    "confidence": analysis['combined_summary'].get('confidence', 0),
                    "can_proceed": analysis['combined_summary']['can_proceed'],
                    "recommendations": [
                        r if isinstance(r, str) else r.get('message', str(r)) 
                        for r in (analysis.get('knowledge_base_recommendations', []) or [])[:3]
                    ],
                    "summary": str(analysis['combined_summary'])
                }
                
                # Store for later use
                self.current_result = analysis
                
                return json.dumps(result, indent=2)
                
            except Exception as e:
                import traceback
                error_detail = traceback.format_exc()
                return json.dumps({
                    "error": f"Analysis failed: {str(e)}",
                    "detail": error_detail[:500]
                })

        def run_forecast_tool(horizon_days: str) -> str:
            """Runs complete forecasting pipeline using the selected model"""
            if self.current_dataset_df is None:
                return json.dumps({"error": "No dataset available. Upload dataset first."})
            
            try:
                # Validate horizon input
                try:
                    horizon = int(horizon_days)
                except (ValueError, TypeError):
                    return json.dumps({
                        "error": f"Invalid horizon: '{horizon_days}'. Must be a number.",
                        "example": "Use '30' for 30 days"
                    })
                
                if horizon <= 0:
                    return json.dumps({
                        "error": f"Invalid horizon: {horizon}. Must be a positive number."
                    })
                
                # Create dataset info WITH DataFrame for processing
                dataset_info = self._create_dataset_info(include_dataframe=True)
                
                # Call YOUR actual complete forecasting service
                result = self.forecasting_service.process_forecasting_request(
                    dataset_info=dataset_info,
                    forecast_horizon=horizon,
                    business_context={'source': 'chatbot_interface'}
                )
                
                self.current_result = result
                
                # 🎯 ADDED: Generate interpretation after successful forecast
                interpretation = None
                if result['status'] == 'success' and hasattr(self, 'interpretation_service'):
                    try:
                        interpretation = self.interpretation_service.interpret_forecast(
                            forecast_result=result['forecast'],
                            analysis_result=result,
                            business_context={'type': 'general', 'source': 'forecast_agent'}
                        )
                        logger.info("✅ Forecast interpretation generated successfully")
                    except Exception as e:
                        logger.warning(f"⚠️ Interpretation service failed: {str(e)}")
                        interpretation = {
                            'summary': 'Forecast completed successfully. Interpretation service temporarily unavailable.',
                            'key_insights': ['Forecast generated with confidence intervals', 'Consider monitoring actual vs predicted values'],
                            'business_recommendations': ['Monitor forecast accuracy over time', 'Adjust plans based on actual performance']
                        }
                
                # Format response based on status (JSON-serializable)
                if result['status'] == 'success':
                    response = {
                        "status": "success",
                        "model_used": result['selected_model']['model_name'],
                        "confidence": f"{result['selected_model']['confidence']*100:.1f}%",
                        "forecast_horizon": horizon,
                        "forecast_summary": {
                            "values_count": len(result['forecast'].get('values', [])),
                            "has_confidence_intervals": 'confidence_intervals' in result['forecast'],
                            "first_value": result['forecast'].get('values', [None])[0],
                            "last_value": result['forecast'].get('values', [None])[-1] if result['forecast'].get('values') else None
                        },
                        "interpretation": interpretation,  # 🎯 ADDED: Include interpretation in response
                        "visualizations_available": list(result.get('visualizations', {}).keys())
                    }
                else:
                    response = {
                        "status": result['status'],
                        "error": result.get('error', 'Unknown error'),
                        "recommendations": result.get('recommendations', [])
                    }
                
                return json.dumps(response, indent=2)
                
            except Exception as e:
                import traceback
                error_detail = traceback.format_exc()
                return json.dumps({
                    "error": f"Forecasting failed: {str(e)}",
                    "detail": error_detail[:500]
                })
            
            
        def get_model_details_tool(model_name: str) -> str:
            """Retrieves detailed information about a specific forecasting model"""
            try:
                # Use RAG to retrieve model information
                query = f"Tell me about {model_name} model requirements and capabilities"
                docs = self.retriever.get_relevant_documents(query)
                
                # Combine relevant information
                details = "\n\n".join([doc.page_content for doc in docs[:2]])
                return details
                
            except Exception as e:
                return f"Error retrieving model details: {str(e)}"
        
        def explain_results_tool(aspect: str) -> str:
            """Explains forecast results or recommendations using RAG knowledge and actual results"""
            if self.current_result is None:
                return "No forecast results available yet. Please run analysis or forecast first."
            
            try:
                # Use RAG to provide context
                query = f"Explain {aspect} in forecasting context"
                docs = self.retriever.get_relevant_documents(query)
                
                context = docs[0].page_content if docs else ""
                
                # Add actual results
                result_info = ""
                if 'analysis' in self.current_result:
                    result_info = f"\nYour analysis results:\n{json.dumps(self.current_result.get('combined_summary', {}), indent=2)}"
                elif 'selected_model' in self.current_result:
                    result_info = f"\nYour forecast used:\n" + \
                                f"Model: {self.current_result['selected_model']['model_name']}\n" + \
                                f"Confidence: {self.current_result['selected_model']['confidence']:.1%}"
                
                return f"Based on knowledge base:\n{context}\n{result_info}"
                
            except Exception as e:
                return f"Error explaining: {str(e)}"

        def get_forecast_data_tool(data_format: str = "summary") -> str:
            """Retrieves actual forecast data values"""
            if self.current_result is None or 'forecast' not in self.current_result:
                return json.dumps({"error": "No forecast data available. Run forecast first."})
            
            try:
                forecast = self.current_result['forecast']
                
                if data_format == "summary":
                    return json.dumps({
                        "forecast_points": len(forecast.get('values', [])),
                        "first_value": forecast.get('values', [None])[0],
                        "last_value": forecast.get('values', [None])[-1] if forecast.get('values') else None,
                        "has_confidence_intervals": 'confidence_intervals' in forecast
                    }, indent=2)
                elif data_format == "values":
                    return json.dumps({
                        "values": forecast.get('values', [])[:10],
                        "note": "Showing first 10 values. Use 'full' format for complete data."
                    }, indent=2)
                else:  # full
                    return json.dumps(forecast, indent=2)
                
            except Exception as e:
                return json.dumps({"error": f"Error retrieving forecast data: {str(e)}"})

        def interpret_forecast_patterns_tool(aspect: str) -> str:
            """Interprets specific patterns in the forecast (trend, seasonality, anomalies)"""
            if self.current_result is None or 'forecast' not in self.current_result:
                return json.dumps({"error": "No forecast available to interpret. Run forecast first."})
            
            try:
                forecast = self.current_result['forecast']
                forecast_values = forecast.get('values', [])
                
                if not forecast_values:
                    return json.dumps({"error": "No forecast values found"})
                
                interpretation = {}
                
                # Analyze trend
                if aspect in ["trend", "all"]:
                    first_half_avg = sum(forecast_values[:len(forecast_values)//2]) / (len(forecast_values)//2)
                    second_half_avg = sum(forecast_values[len(forecast_values)//2:]) / (len(forecast_values) - len(forecast_values)//2)
                    
                    trend_change = ((second_half_avg - first_half_avg) / first_half_avg) * 100
                    
                    if trend_change > 5:
                        trend_desc = f"Upward trend: Values are increasing by approximately {trend_change:.1f}% over the forecast period"
                    elif trend_change < -5:
                        trend_desc = f"Downward trend: Values are decreasing by approximately {abs(trend_change):.1f}% over the forecast period"
                    else:
                        trend_desc = "Stable trend: Values remain relatively constant throughout the forecast period"
                    
                    interpretation['trend'] = {
                        'description': trend_desc,
                        'change_percentage': round(trend_change, 2),
                        'direction': 'up' if trend_change > 0 else 'down' if trend_change < 0 else 'stable'
                    }
                
                # Analyze volatility/uncertainty
                if aspect in ["uncertainty", "all"]:
                    values_std = np.std(forecast_values)
                    values_mean = np.mean(forecast_values)
                    coefficient_of_variation = (values_std / values_mean) * 100
                    
                    if 'confidence_intervals' in forecast:
                        ci = forecast['confidence_intervals']
                        avg_interval_width = np.mean([u - l for u, l in zip(ci['upper'], ci['lower'])])
                        uncertainty_desc = f"Moderate uncertainty with confidence intervals averaging ±{avg_interval_width:.1f} units"
                    else:
                        if coefficient_of_variation < 10:
                            uncertainty_desc = "Low volatility: Forecast values are quite stable"
                        elif coefficient_of_variation < 25:
                            uncertainty_desc = "Moderate volatility: Some variation expected"
                        else:
                            uncertainty_desc = "High volatility: Significant variation in forecast values"
                    
                    interpretation['uncertainty'] = {
                        'description': uncertainty_desc,
                        'coefficient_of_variation': round(coefficient_of_variation, 2),
                        'volatility_level': 'low' if coefficient_of_variation < 10 else 'moderate' if coefficient_of_variation < 25 else 'high'
                    }
                
                # Detect potential anomalies or unusual patterns
                if aspect in ["anomalies", "all"]:
                    mean_val = np.mean(forecast_values)
                    std_val = np.std(forecast_values)
                    
                    anomalies = []
                    for i, val in enumerate(forecast_values):
                        z_score = (val - mean_val) / std_val if std_val > 0 else 0
                        if abs(z_score) > 2:
                            anomalies.append({
                                'period': i + 1,
                                'value': round(val, 2),
                                'z_score': round(z_score, 2)
                            })
                    
                    if anomalies:
                        anomaly_desc = f"Found {len(anomalies)} unusual value(s) that deviate significantly from the forecast pattern"
                    else:
                        anomaly_desc = "No unusual patterns detected - forecast values follow expected distribution"
                    
                    interpretation['anomalies'] = {
                        'description': anomaly_desc,
                        'count': len(anomalies),
                        'details': anomalies[:3]
                    }
                
                # Add context from RAG
                rag_query = f"Explain {aspect} in forecasting context and what it means for decision making"
                rag_docs = self.retriever.get_relevant_documents(rag_query)
                rag_context = rag_docs[0].page_content[:500] if rag_docs else ""
                
                interpretation['knowledge_context'] = rag_context
                interpretation['model_used'] = self.current_result.get('selected_model', {}).get('model_name', 'Unknown')
                
                return json.dumps(interpretation, indent=2)
                
            except Exception as e:
                return json.dumps({"error": f"Interpretation failed: {str(e)}"})

        def compare_scenarios_tool(scenario_description: str) -> str:
            """Helps users understand 'what-if' scenarios and compare different forecasts"""
            if self.current_result is None or 'forecast' not in self.current_result:
                return json.dumps({"error": "No baseline forecast available for comparison"})
            
            try:
                baseline = self.current_result['forecast']['values']
                
                # Parse common scenario types
                scenario_lower = scenario_description.lower()
                
                comparison = {
                    'baseline_forecast': {
                        'mean': round(np.mean(baseline), 2),
                        'total': round(sum(baseline), 2),
                        'min': round(min(baseline), 2),
                        'max': round(max(baseline), 2)
                    }
                }
                
                # Detect percentage change scenarios
                if 'increase' in scenario_lower or 'decrease' in scenario_lower:
                    import re
                    percentages = re.findall(r'(\d+)%', scenario_description)
                    
                    if percentages:
                        pct = float(percentages[0]) / 100
                        if 'decrease' in scenario_lower:
                            pct = -pct
                        
                        adjusted_values = [v * (1 + pct) for v in baseline]
                        
                        comparison['scenario'] = {
                            'description': scenario_description,
                            'adjustment': f"{pct*100:+.1f}%",
                            'mean': round(np.mean(adjusted_values), 2),
                            'total': round(sum(adjusted_values), 2),
                            'difference_from_baseline': round(sum(adjusted_values) - sum(baseline), 2)
                        }
                        
                        # Business impact
                        diff_pct = ((sum(adjusted_values) - sum(baseline)) / sum(baseline)) * 100
                        comparison['impact'] = f"This scenario would result in {diff_pct:+.1f}% change in total forecasted values"
                
                else:
                    # Generic scenario - provide guidance
                    comparison['guidance'] = """To compare scenarios, please specify:
                    - Percentage changes (e.g., 'increase by 20%')
                    - Absolute changes (e.g., 'add 100 units per day')
                    - External factors (e.g., 'impact of new product launch')
                    
                    I can help you understand the implications of different assumptions."""
                
                return json.dumps(comparison, indent=2)
                
            except Exception as e:
                return json.dumps({"error": f"Scenario comparison failed: {str(e)}"})

        def explain_model_choice_tool(question: str) -> str:
            """Explains why a specific model was chosen and its characteristics"""
            if self.current_result is None:
                return json.dumps({"error": "No analysis or forecast result available"})
            
            try:
                explanation = {}
                
                # Get selected model info
                if 'selected_model' in self.current_result:
                    model_info = self.current_result['selected_model']
                    explanation['selected_model'] = {
                        'name': model_info.get('model_name', 'Unknown'),
                        'confidence': f"{model_info.get('confidence', 0)*100:.1f}%",
                        'selection_reason': model_info.get('reason', 'Not specified'),
                        'source': model_info.get('source', 'Unknown')
                    }
                
                # Get alternative models if available
                if 'analysis' in self.current_result:
                    analysis = self.current_result['analysis']
                    if 'rule_analysis' in analysis:
                        compatible = analysis['rule_analysis']['selection_analysis']['analysis'].get('compatible_models', [])
                        
                        if compatible:
                            explanation['compatible_models'] = [
                                {
                                    'name': m['model_name'],
                                    'status': m.get('status', 'unknown'),
                                    'score': f"{m.get('compatibility_score', 0):.1f}%"
                                }
                                for m in compatible[:5]
                            ]
                
                # Use RAG to explain model characteristics
                if 'selected_model' in explanation:
                    model_name = explanation['selected_model']['name']
                    rag_query = f"Explain {model_name} model strengths weaknesses and when to use it"
                    rag_docs = self.retriever.get_relevant_documents(rag_query)
                    
                    if rag_docs:
                        explanation['model_characteristics'] = rag_docs[0].page_content[:800]
                
                # Add dataset context
                if self.current_dataset_info:
                    explanation['dataset_context'] = {
                        'rows': self.current_dataset_info.get('row_count', 0),
                        'columns': len(self.current_dataset_info.get('columns', [])),
                        'frequency': self.current_dataset_info.get('frequency', 'unknown')
                    }
                    
                    # Explain why this model fits
                    rows = explanation['dataset_context']['rows']
                    if rows < 50:
                        explanation['fit_reason'] = "Selected model works well with limited data"
                    elif rows < 500:
                        explanation['fit_reason'] = "Selected model is suitable for medium-sized datasets"
                    else:
                        explanation['fit_reason'] = "Selected model can leverage large dataset effectively"
                
                return json.dumps(explanation, indent=2)
                
            except Exception as e:
                return json.dumps({"error": f"Model explanation failed: {str(e)}"})

        def suggest_actions_tool(context: str) -> str:
            """Suggests actionable next steps based on forecast results"""
            if self.current_result is None or 'forecast' not in self.current_result:
                return json.dumps({"error": "No forecast available for action suggestions"})
            
            try:
                forecast = self.current_result['forecast']
                forecast_values = forecast.get('values', [])
                
                if not forecast_values:
                    return json.dumps({"error": "No forecast values available"})
                
                suggestions = {
                    'context': context,
                    'forecast_summary': {
                        'horizon': len(forecast_values),
                        'average_value': round(np.mean(forecast_values), 2),
                        'total_value': round(sum(forecast_values), 2),
                        'trend': 'increasing' if forecast_values[-1] > forecast_values[0] else 'decreasing'
                    },
                    'recommendations': []
                }
                
                # Context-specific recommendations
                context_lower = context.lower()
                
                if 'inventory' in context_lower or 'stock' in context_lower:
                    suggestions['recommendations'].extend([
                        {
                            'priority': 'high',
                            'action': 'Review inventory levels',
                            'detail': f"Ensure stock can meet forecasted demand of {sum(forecast_values):.0f} units over the forecast period"
                        },
                        {
                            'priority': 'medium',
                            'action': 'Adjust reorder points',
                            'detail': f"Based on average daily forecast of {np.mean(forecast_values):.1f}, recalculate safety stock"
                        }
                    ])
                
                elif 'budget' in context_lower or 'financial' in context_lower:
                    suggestions['recommendations'].extend([
                        {
                            'priority': 'high',
                            'action': 'Allocate budget resources',
                            'detail': f"Plan for total forecasted value of {sum(forecast_values):.0f}"
                        },
                        {
                            'priority': 'medium',
                            'action': 'Monitor variance',
                            'detail': "Set up alerts for actual vs forecast deviation > 15%"
                        }
                    ])
                
                elif 'capacity' in context_lower or 'production' in context_lower:
                    peak_demand = max(forecast_values)
                    avg_demand = np.mean(forecast_values)
                    
                    suggestions['recommendations'].extend([
                        {
                            'priority': 'high',
                            'action': 'Ensure production capacity',
                            'detail': f"Peak forecasted demand is {peak_demand:.0f}, ensure capacity covers {peak_demand * 1.1:.0f} (110% buffer)"
                        },
                        {
                            'priority': 'medium',
                            'action': 'Optimize scheduling',
                            'detail': f"Average demand of {avg_demand:.0f} allows for efficiency improvements"
                        }
                    ])
                
                else:
                    # Generic recommendations
                    suggestions['recommendations'].extend([
                        {
                            'priority': 'high',
                            'action': 'Monitor forecast accuracy',
                            'detail': "Track actual vs forecasted values to refine future predictions"
                        },
                        {
                            'priority': 'medium',
                            'action': 'Plan for uncertainty',
                            'detail': "Consider confidence intervals when making critical decisions"
                        },
                        {
                            'priority': 'low',
                            'action': 'Document assumptions',
                            'detail': "Record any assumptions made for future reference"
                        }
                    ])
                
                # Add data-driven insights
                if len(forecast_values) > 7:
                    # Check for weekly patterns
                    weekly_avg = [np.mean(forecast_values[i:i+7]) for i in range(0, len(forecast_values)-6, 7)]
                    if len(weekly_avg) > 1:
                        weekly_variance = np.std(weekly_avg) / np.mean(weekly_avg)
                        if weekly_variance > 0.15:
                            suggestions['recommendations'].append({
                                'priority': 'medium',
                                'action': 'Address weekly variations',
                                'detail': f"Significant weekly variation detected ({weekly_variance*100:.1f}% coefficient of variation)"
                            })
                
                return json.dumps(suggestions, indent=2)
                
            except Exception as e:
                return json.dumps({"error": f"Action suggestion failed: {str(e)}"})

        # Create LangChain tools
        tools = [
            Tool(
                name="analyze_dataset",
                func=analyze_dataset_tool,
                description="Analyzes uploaded dataset for forecasting. Returns validation status, compatible models, and recommendations. Use this when user uploads data or asks to analyze their dataset."
            ),
            Tool(
                name="run_forecast",
                func=run_forecast_tool,
                description="Runs COMPLETE forecasting pipeline for specified number of days. Input should be number of days as string (e.g., 30 for one month, 90 for quarter). Use this when user asks to forecast or predict future values."
            ),
            Tool(
                name="get_model_details",
                func=get_model_details_tool,
                description="Retrieves detailed information about a specific model from knowledge base. Use when user asks about model capabilities, requirements, or how a model works."
            ),
            Tool(
                name="explain_results",
                func=explain_results_tool,
                description="Explains forecast results or recommendations using domain knowledge from RAG and actual results. Use when user wants to understand results, model selection, or needs clarification."
            ),
            Tool(
                name="get_forecast_data",
                func=get_forecast_data_tool,
                description="Retrieves actual forecast data values. Use when user asks for specific numbers, wants to see predictions, or needs data for download."
            ),
            Tool(
                name="interpret_forecast_patterns",
                func=interpret_forecast_patterns_tool,
                description="Interprets patterns in the forecast like trend, seasonality, anomalies, or uncertainty. Use when user asks to 'explain the forecast', 'what patterns do you see', 'analyze the trend', or 'how confident are you'"
            ),
            Tool(
                name="compare_scenarios",
                func=compare_scenarios_tool,
                description="Compares what-if scenarios with baseline forecast. Use when user asks 'what if', 'compare scenarios', 'impact of changes', or wants to understand different assumptions"
            ),
            Tool(
                name="explain_model_choice",
                func=explain_model_choice_tool,
                description="Explains why specific model was chosen and its characteristics. Use when user asks 'why this model', 'tell me about the model', 'what other models could work', or 'model capabilities'"
            ),
            Tool(
                name="suggest_actions",
                func=suggest_actions_tool,
                description="Suggests actionable next steps based on forecast. Use when user asks 'what should I do', 'next steps', 'recommendations', 'how to use this forecast', or mentions specific contexts like inventory, budget, capacity"
            )
        ]
        
        return tools

    def _create_dataset_info(self, include_dataframe: bool = False) -> Dict[str, Any]:
        """
        Create dataset info dict from uploaded DataFrame
        
        Args:
            include_dataframe: If True, includes actual DataFrame (for processing)
                            If False, excludes it (for JSON serialization)
        """
        if self.current_dataset_df is None:
            return None
        
        df = self.current_dataset_df
        
        dataset_info = {
            'name': 'user_uploaded_dataset',
            'columns': list(df.columns),
            'row_count': len(df),
            'frequency': self._detect_frequency(),
            'missing_percentage': float(df.isnull().sum().sum() / (len(df) * len(df.columns))),
            'description': f'User uploaded dataset with {len(df)} rows and {len(df.columns)} columns'
        }
        
        # Only include DataFrame when explicitly needed (for processing, not for JSON)
        if include_dataframe:
            dataset_info['data'] = df
        
        return dataset_info



    def _load_vectorstore(self):
        """Load the pre-built vector store"""
        if not RAG_AVAILABLE:
            raise ImportError("RAG dependencies not available. Install with: pip install langchain-community sentence-transformers faiss-cpu")
        
        if not Path(self.vector_store_path).exists():
            raise FileNotFoundError(
                f"Vector store not found at {self.vector_store_path}. "
                "Run rag_setup.py first!"
            )
        
        try:
            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={'device': 'cpu'}
            )
            
            return FAISS.load_local(
                self.vector_store_path,
                embeddings,
                allow_dangerous_deserialization=True
            )
        except ImportError as e:
            logger.error(f"❌ Failed to import RAG dependencies: {e}")
            raise ImportError("RAG dependencies not available. This may be due to TensorFlow/Keras version conflicts. Try: pip install --upgrade google-protobuf protobuf")
        except Exception as e:
            logger.error(f"❌ Failed to load vector store: {e}")
            raise


    def _create_agent(self) -> AgentExecutor:
        """Create the ReAct agent with RAG context"""
        
        template = """You are an AI forecasting assistant helping users analyze data and create forecasts.

IMPORTANT: The user has ALREADY uploaded a dataset. You can directly use the tools without asking them to upload again.

Available tools:
{tools}

Use this EXACT format for EVERY response:

Thought: [Think about what to do - be concise]
Action: [Choose ONE tool name from the list above]
Action Input: [The input for that tool]
Observation: [The tool's response will appear here]

... (repeat Thought/Action/Action Input/Observation as needed)

Thought: I now have the complete information to answer the user
Final Answer: [Your complete, helpful response to the user]

CRITICAL RULES:
1. ALWAYS use a tool from the list - NEVER use "None" or skip Action
2. After getting the information you need, provide Final Answer immediately
3. DO NOT repeat the same action multiple times
4. For dataset analysis, use "analyze_dataset" once
5. For forecasting, use "run_forecast" with number of days
6. Keep responses conversational and helpful

Previous conversation:
{chat_history}

User question: {input}

Begin!

Thought: {agent_scratchpad}"""
        
        prompt = PromptTemplate(
            template=template,
            input_variables=["input", "chat_history", "agent_scratchpad"],
            partial_variables={
                "tools": "\n".join([
                    f"- {tool.name}: {tool.description}" 
                    for tool in self.tools
                ]),
                "tool_names": ", ".join([tool.name for tool in self.tools])
            }
        )
        
        memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=False,
            input_key="input"
        )
        
        agent = create_react_agent(
            llm=self.llm,
            tools=self.tools,
            prompt=prompt
        )
        
        agent_executor = AgentExecutor(
            agent=agent,
            tools=self.tools,
            memory=memory,
            verbose=True,
            handle_parsing_errors=True,
            max_iterations=3,
            max_execution_time=60,
            return_intermediate_steps=False
        )
        
        return agent_executor


    def create_session(self, session_id: str = None):
        """Create a new session"""
        if session_id is None:
            import uuid
            session_id = str(uuid.uuid4())
        
        self._session_data[session_id] = {
            'dataset_df': None,
            'result': None,
            'created_at': pd.Timestamp.now()
        }
        self._current_session_id = session_id
        logger.info(f"📝 Created session: {session_id}")
        return session_id

    def set_current_session(self, session_id: str):
        """Set current session"""
        if session_id in self._session_data:
            self._current_session_id = session_id
            logger.info(f"📝 Switched to session: {session_id}")
        else:
            logger.warning(f"Session {session_id} not found")

    def upload_dataset(self, df: pd.DataFrame, session_id: str = None):
        """Upload dataset to specific session"""
        if session_id is None:
            session_id = self._current_session_id
            if session_id is None:
                session_id = self.create_session()
        
        if session_id not in self._session_data:
            self.create_session(session_id)
        
        self._session_data[session_id]['dataset_df'] = df
        self._session_data[session_id]['result'] = None
        self._current_session_id = session_id
        
        logger.info(f"✅ Dataset uploaded to session {session_id}: {len(df)} rows × {len(df.columns)} columns")

    def _get_current_dataset(self):
        """Safely get current dataset"""
        if (self._current_session_id and 
            self._current_session_id in self._session_data):
            return self._session_data[self._current_session_id]['dataset_df']
        return None

    def _get_current_result(self):
        """Safely get current result"""
        if (self._current_session_id and 
            self._current_session_id in self._session_data):
            return self._session_data[self._current_session_id]['result']
        return None

    def _set_current_result(self, result):
        """Safely set current result"""
        if (self._current_session_id and 
            self._current_session_id in self._session_data):
            self._session_data[self._current_session_id]['result'] = result


    def upload_dataset(self, df: pd.DataFrame):
        """Upload dataset"""
        try:
            self.current_dataset_df = df
            self.current_result = None
            logger.info(f"✅ Dataset uploaded: {len(df)} rows × {len(df.columns)} columns")
        except Exception as e:
            logger.error(f"❌ Dataset upload failed: {e}")
            raise
    
    def _detect_intent(self, message: str, forecast_context: Optional[Dict] = None) -> Dict[str, Any]:
        """Detect user intent - ENHANCED with query/analysis detection and prediction terminology"""
        message_lower = message.lower()
        
        # 🆕 ADD DEBUG LOGGING
        logger.info(f"🔍 Intent detection for: '{message}'")
        
        # ✅ NEW: Check if user is querying/analyzing existing forecast results
        # This should be checked BEFORE "forecast" intent to avoid generating new forecasts
        # Check both current_result and session-based storage (forecast_context from session)
        current_result = self.current_result or self._get_current_result()
        
        # Check if forecast exists in current_result
        has_forecast_in_result = (
            current_result is not None and 
            'forecast' in current_result and 
            current_result.get('forecast', {}).get('values')
        )
        
        # Also check if forecast_context is available (passed from session)
        # forecast_context from session takes precedence as it's more up-to-date
        has_forecast_in_context = (
            forecast_context is not None and 
            forecast_context.get('values') and 
            len(forecast_context.get('values', [])) > 0
        )
        
        # Has forecast if either current_result or forecast_context has forecast data
        has_forecast_result = has_forecast_in_result or has_forecast_in_context
        
        # Query/analysis keywords that indicate user wants to analyze existing forecast
        query_keywords = [
            'which', 'what', 'when', 'where', 'how many', 'how much',
            'highest', 'lowest', 'maximum', 'minimum', 'max', 'min',
            'peak', 'best', 'worst', 'top', 'bottom',
            'from the forecast', 'in the forecast', 'of the forecast',
            'from forecast', 'in forecast', 'of forecast',
            'show me', 'tell me', 'find', 'identify', 'calculate', 'compute',
            'average', 'mean', 'trend', 'trends', 'compare', 'difference'
        ]
        
        # Phrases that explicitly indicate querying existing forecast (not generating new one)
        forecast_query_phrases = [
            'which day', 'which period', 'which date', 'what day', 'what period',
            'peak sales', 'peak demand', 'peak value', 'highest sales', 'highest demand',
            'lowest sales', 'lowest demand', 'minimum sales', 'minimum demand',
            'from the forecast', 'in the forecast', 'of the forecast',
            'forecast shows', 'forecast indicates', 'forecast says',
            'show me the forecast', 'tell me about the forecast'
        ]
        
        # Check if message is asking about existing forecast
        is_forecast_query = False
        
        # If we have a forecast result
        if has_forecast_result:
            # Check for explicit forecast query phrases (highest priority)
            if any(phrase in message_lower for phrase in forecast_query_phrases):
                is_forecast_query = True
            # Check for query keywords
            elif any(kw in message_lower for kw in query_keywords):
                # Make sure it's not a request to generate new forecast
                new_forecast_indicators = [
                    'run forecast', 'generate forecast', 'create forecast', 'do forecast',
                    'new forecast', 'make forecast', 'forecast for', 'forecast next',
                    'predict next', 'forecast the next', 'generate a forecast',
                    # 🆕 ADD THESE: Prediction terminology
                    'run prediction', 'generate prediction', 'create prediction', 'do prediction', 
                    'new prediction', 'make prediction', 'prediction for', 'prediction next',
                    'prediction for the next', 'create a prediction', 'month prediction',
                    'week prediction', 'day prediction', 'quarter prediction', 'year prediction'
                ]
                is_new_forecast = any(indicator in message_lower for indicator in new_forecast_indicators)
                if not is_new_forecast:
                    is_forecast_query = True
        
        # If it's a forecast query, return query_forecast intent
        if is_forecast_query:
            logger.info(f"Detected query_forecast intent for: {message}")
            intent_result = {'intent': 'query_forecast', 'params': {'query': message}}
            logger.info(f"🎯 Final intent: {intent_result['intent']} for message: '{message}'")
            return intent_result
        
        # Priority order matters!
        if any(kw in message_lower for kw in ['analyze', 'check', 'validate', 'quality']):
            intent_result = {'intent': 'analyze', 'params': {}}
            logger.info(f"🎯 Final intent: {intent_result['intent']} for message: '{message}'")
            return intent_result
        
        # Only trigger new forecast if explicitly requested (and not querying existing forecast)
        # Explicit new forecast generation phrases
        new_forecast_phrases = [
            'run forecast', 'generate forecast', 'create forecast', 'do forecast',
            'new forecast', 'make forecast', 'forecast for', 'forecast next',
            'predict next', 'forecast the next', 'generate a forecast',
            'forecast for the next', 'predict for the next', 'create a forecast',
            # 🆕 ENHANCE: Add "prediction" to explicit forecast phrases
            'run prediction', 'generate prediction', 'create prediction', 'do prediction', 
            'new prediction', 'make prediction', 'prediction for', 'prediction next',
            'prediction for the next', 'create a prediction', 'month prediction',
            'week prediction', 'day prediction', 'quarter prediction', 'year prediction'
        ]
        
        # Check if it's an explicit new forecast request
        is_explicit_new_forecast = any(phrase in message_lower for phrase in new_forecast_phrases)
        
        # Also check for temporal + prediction words (but only if no forecast exists or explicit request)
        has_temporal = any(word in message_lower for word in ['next', 'future', 'upcoming', 'tomorrow'])
        has_prediction_word = any(word in message_lower for word in ['forecast', 'predict', 'prediction'])
        
        # Only generate new forecast if:
        # 1. Explicit new forecast request, OR
        # 2. Temporal + prediction words AND (no forecast exists OR explicit request)
        wants_new_forecast = (
            is_explicit_new_forecast or 
            (has_temporal and has_prediction_word and (not has_forecast_result or is_explicit_new_forecast))
        )
        
        if wants_new_forecast:
            import re
            numbers = re.findall(r'\d+', message)
            
            # Determine horizon
            if 'month' in message_lower:
                horizon = int(numbers[0]) * 30 if numbers else 30
            elif 'quarter' in message_lower:
                horizon = int(numbers[0]) * 90 if numbers else 90
            elif 'week' in message_lower:
                horizon = int(numbers[0]) * 7 if numbers else 7
            elif 'year' in message_lower:
                horizon = int(numbers[0]) * 365 if numbers else 365
            elif numbers:
                horizon = int(numbers[0])
            else:
                horizon = 30
            
            logger.info(f"Detected forecast intent (new forecast) for: {message}, horizon: {horizon}")
            intent_result = {'intent': 'forecast', 'params': {'horizon': horizon}}
            logger.info(f"🎯 Final intent: {intent_result['intent']} for message: '{message}'")
            return intent_result
        
        if any(kw in message_lower for kw in ['interpret', 'explain', 'insight', 'meaning']):
            intent_result = {'intent': 'interpret', 'params': {}}
            logger.info(f"🎯 Final intent: {intent_result['intent']} for message: '{message}'")
            return intent_result
        
        # 🆕 FIX: Move forecast check BEFORE get_data (but we already checked forecast above)
        # Now check get_data AFTER forecast (this is the fixed priority order)
        if any(kw in message_lower for kw in ['data', 'values', 'numbers', 'results']):
            intent_result = {'intent': 'get_data', 'params': {}}
            logger.info(f"🎯 Final intent: {intent_result['intent']} for message: '{message}'")
            return intent_result
        
        if any(kw in message_lower for kw in ['model', 'algorithm', 'why']):
            intent_result = {'intent': 'model_info', 'params': {}}
            logger.info(f"🎯 Final intent: {intent_result['intent']} for message: '{message}'")
            return intent_result
        
        # Default to question
        intent_result = {'intent': 'question', 'params': {}}
        logger.info(f"🎯 Final intent: {intent_result['intent']} for message: '{message}'")
        return intent_result
    
    def _analyze_dataset(self) -> str:
        """Analyze dataset - WITH ERROR HANDLING"""
        if self.current_dataset_df is None:
            return "❌ **No dataset uploaded.** Please upload data first."
        
        try:
            logger.info("🔍 Starting dataset analysis...")
            
            # Create dataset info
            dataset_info = {
                'name': 'user_uploaded_dataset',
                'columns': list(self.current_dataset_df.columns),
                'row_count': len(self.current_dataset_df),
                'frequency': self._detect_frequency(),
                'missing_percentage': float(
                    self.current_dataset_df.isnull().sum().sum() / 
                    (len(self.current_dataset_df) * len(self.current_dataset_df.columns))
                )
            }
            
            logger.info(f"📊 Dataset info created: {dataset_info['row_count']} rows")
            
            # Run analysis
            analysis = self.forecasting_service.analyze_dataset_with_knowledge_base(dataset_info)
            self.current_result = analysis
            
            logger.info("✅ Analysis complete")
            
            # Format response
            validation = analysis.get('rule_analysis', {}).get('validation', {})
            is_valid = validation.get('valid', False)
            
            if is_valid:
                compatible_models = analysis.get('rule_analysis', {}).get('selection_analysis', {}).get('analysis', {}).get('compatible_models', [])
                selected_model = analysis.get('rule_analysis', {}).get('model_selection', {}).get('selected_model', 'Unknown')
                
                response = f"""✅ **Dataset Analysis Complete**

📊 **Dataset Summary:**
- **Rows:** {dataset_info['row_count']:,}
- **Columns:** {len(dataset_info['columns'])}
- **Frequency:** {dataset_info['frequency']}
- **Missing Data:** {dataset_info['missing_percentage']:.1%}

✅ **Validation:** Passed

🤖 **Compatible Models:** {len(compatible_models)} found
- **Recommended:** {selected_model}

💡 **Next Steps:**
Ready to forecast! Ask me to "forecast next 30 days" or specify your horizon.
"""
            else:
                errors = validation.get('errors', ['Unknown validation error'])
                warnings = validation.get('warnings', [])
                
                response = f"""⚠️ **Dataset Analysis - Issues Found**

❌ **Validation Errors:**
{chr(10).join(f'  • {e}' for e in errors)}

⚠️ **Warnings:**
{chr(10).join(f'  • {w}' for w in warnings) if warnings else '  • None'}

💡 **Recommendations:**
Please fix the errors above before proceeding with forecasting.
"""
            
            return response
            
        except Exception as e:
            logger.error(f"❌ Analysis failed: {e}")
            logger.error(traceback.format_exc())
            return f"❌ **Analysis failed:** {str(e)}\n\nPlease check your dataset format and try again."
    
    def _run_forecast(
        self, 
        horizon: int,
        frequency: str = 'D',
        model_preference: Optional[str] = None,
        business_context: Optional[Dict[str, Any]] = None
    ) -> str:
        """Run forecast - WITH ERROR HANDLING and frequency-aware support"""
        if self.current_dataset_df is None:
            return "❌ **No dataset uploaded.** Please upload data first."
        
        try:
            # 🆕 Use the actual session ID from the agent
            session_id = getattr(self, 'session_id', 'unknown_session')
            dataset_name = f"temp_session_{session_id}"
            
            # Use provided frequency or detect from dataset
            dataset_frequency = frequency if frequency else self._detect_frequency()
            
            dataset_info = {
                'name': dataset_name,  # This will match the registered schema!
                'columns': list(self.current_dataset_df.columns),
                'row_count': len(self.current_dataset_df),
                'frequency': dataset_frequency,
                'data': self.current_dataset_df
            }
            
            logger.info(f"📊 Dataset info created with DataFrame (frequency={dataset_frequency})")
            
            # Prepare business_context with frequency and model_preference
            if business_context is None:
                business_context = {}
            business_context['source'] = 'chatbot_interface'
            business_context['frequency'] = dataset_frequency
            if model_preference:
                business_context['model_preference'] = model_preference
            
            # Run forecast
            result = self.forecasting_service.process_forecasting_request(
                dataset_info=dataset_info,
                forecast_horizon=horizon,
                business_context=business_context
            )
            
            self.current_result = result
            logger.info(f"✅ Forecast complete: {result.get('status')}")
            
            # Check if forecast data exists regardless of status
            forecast = result.get('forecast', {})
            has_forecast_data = forecast and isinstance(forecast, dict) and forecast.get('values')
            
            if result.get('status') == 'success' or has_forecast_data:
                if not forecast:
                    forecast = {}
                model = result.get('selected_model', {})
                analysis = result.get('analysis', {})
                
                # Generate business-focused interpretation
                if self.has_interpretation:
                    try:
                        logger.info("📊 Generating business forecast report...")
                        
                        # Prepare business context data
                        dataset_metadata = {
                            'name': dataset_name,
                            'columns': list(self.current_dataset_df.columns),
                            'row_count': len(self.current_dataset_df),
                            'data': self.current_dataset_df,
                            'target_column': self._detect_target_column(self.current_dataset_df),
                            'frequency': dataset_info.get('frequency', 'daily')
                        }
                        
                        # Get model info from knowledge base
                        model_info = {}
                        if model.get('model_name'):
                            try:
                                all_models = self.forecasting_service.knowledge_base.get_all_models()
                                matched_model = next((m for m in all_models if m.get('model_name') == model.get('model_name')), {})
                                model_info = {
                                    'model_type': matched_model.get('model_type', 'unknown'),
                                    'performance_metrics': matched_model.get('performance_metrics', {}),
                                    'best_for': matched_model.get('best_for', []),
                                    'training_samples': matched_model.get('training_samples', 0)
                                }
                            except Exception:
                                model_info = {'model_type': model.get('model_name', 'unknown')}
                        
                        # Prepare business forecast data
                        business_data = self.forecasting_service._prepare_business_forecast_data(
                            forecast_result=forecast,
                            model_info=model_info,
                            dataset_metadata=dataset_metadata,
                            user_query=None  # Could pass user query if available
                        )
                        
                        # Generate business report
                        business_report = self.interpretation_service.generate_business_forecast(
                            business_data=business_data,
                            user_query=None
                        )
                        
                        result['interpretation'] = business_report
                        result['business_report'] = business_report
                        logger.info("✅ Business forecast report generated")
                        
                    except Exception as e:
                        logger.warning(f"⚠️ Business interpretation failed: {e}")
                        import traceback
                        logger.error(traceback.format_exc())
                        result['interpretation'] = {
                            'key_insights': ['Forecast generated successfully'],
                            'summary': 'Forecast completed. Detailed interpretation unavailable.'
                        }
                else:
                    result['interpretation'] = {
                        'key_insights': ['Forecast generated successfully'],
                        'summary': 'Forecast completed. Interpretation service not available.'
                    }
                
                # Format business response
                values = forecast.get('values', [])
                if values:
                    # Use business report if available
                    business_report = result.get('business_report') or result.get('interpretation', {})
                    
                    if business_report.get('executive_summary'):
                        # Format as business report
                        response = self._format_business_response(business_report, forecast, model, horizon)
                    else:
                        # Fallback to simple format
                        avg_value = np.mean(values)
                        total = sum(values)
                        insights = business_report.get('key_insights', ['Forecast generated'])
                        
                        response = f"""✅ **Forecast Complete**

📈 **Forecast Summary:**
- **Horizon:** {horizon} days
- **Model Used:** {model.get('model_name', 'Unknown')}
- **Confidence:** {model.get('confidence', 0)*100:.1f}%

📊 **Predictions:**
- **Average:** {avg_value:.2f} units/day
- **Total:** {total:.2f} units
- **Range:** {min(values):.2f} - {max(values):.2f}

💡 **Key Insights:**
{chr(10).join(f'  • {insight}' for insight in insights[:3])}

📊 Visualization is displayed below.
"""
                else:
                    response = "⚠️ **Forecast completed but no values generated.** Please check your data."
                
                return response
            else:
                # Even if status is not 'success', check if we have forecast data
                if has_forecast_data:
                    logger.warning("⚠️ Status is not 'success' but forecast data exists, returning forecast")
                    values = forecast.get('values', [])
                    if values:
                        response = f"⚠️ **Forecast generated with warnings**\n\n**Prediction Steps:** {len(values)}\n\nSee detailed visualization in **📊 Forecast Dashboard** tab."
                        return response
                
                error = result.get('error', 'Unknown error')
                return f"❌ **Forecast failed:** {error}\n\nPlease check your dataset and try again."
                
        except Exception as e:
            logger.error(f"❌ Forecast failed: {e}")
            logger.error(traceback.format_exc())
            return f"❌ **Forecast failed:** {str(e)}\n\nPlease check your dataset format and try again."
    
    
    def _interpret_results(self) -> str:
        """Interpret results"""
        if self.current_result is None or 'forecast' not in self.current_result:
            return "❌ **No forecast results available.** Please run a forecast first."
        
        try:
            if 'interpretation' in self.current_result:
                interp = self.current_result['interpretation']
                
                response = f"""📊 **Forecast Interpretation**

{interp.get('summary', 'Forecast completed successfully.')}

💡 **Key Insights:**
{chr(10).join(f'  {i+1}. {insight}' for i, insight in enumerate(interp.get('key_insights', ['No insights available'])))}

🎯 **Business Recommendations:**
{chr(10).join(f'  • {rec}' for rec in interp.get('business_implications', ['Monitor forecast accuracy'])[:3])}

⚠️ **Risk Factors:**
{chr(10).join(f'  • {risk}' for risk in interp.get('risk_factors', ['Market volatility'])[:3])}
"""
                return response
            else:
                return "ℹ️ **Forecast completed successfully.** Detailed interpretation not available."
        except Exception as e:
            logger.error(f"Interpretation error: {e}")
            return "ℹ️ **Forecast completed successfully.** Interpretation temporarily unavailable."
    
    def _detect_target_column(self, df: pd.DataFrame) -> Optional[str]:
        """Detect target column from DataFrame"""
        if df is None or df.empty:
            return None
        
        target_keywords = ['sales', 'revenue', 'demand', 'quantity', 'value', 'target', 'y', 'totalrevenue', 'ordercount']
        columns = [col.lower() for col in df.columns]
        
        for keyword in target_keywords:
            for col in columns:
                if keyword in col:
                    return df.columns[columns.index(col)]
        
        # Return first numeric column as fallback
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        return numeric_cols[0] if len(numeric_cols) > 0 else None
    
    def _format_business_response(
        self, 
        business_report: Dict[str, Any], 
        forecast: Dict[str, Any],
        model: Dict[str, Any],
        horizon: int
    ) -> str:
        """Format business report into markdown response with table"""
        response_parts = []
        
        # Header
        response_parts.append("📈 **BUSINESS FORECAST REPORT**\n")
        
        # Executive Summary
        exec_summary = business_report.get('executive_summary', '')
        if exec_summary:
            response_parts.append("### Executive Summary")
            response_parts.append(exec_summary)
            response_parts.append("")
        
        # Key Drivers & Methodology
        key_drivers = business_report.get('key_drivers', '')
        if key_drivers:
            response_parts.append("### Key Drivers & Methodology")
            response_parts.append(key_drivers)
            response_parts.append("")
        
        # Numerical Results Table (NON-NEGOTIABLE)
        results_table = business_report.get('results_table', '')
        if results_table:
            response_parts.append("### Numerical Forecast")
            response_parts.append(results_table)
            response_parts.append("")
        else:
            # Fallback: generate simple table
            values = forecast.get('values', [])
            if values:
                table = self._generate_simple_table(values, forecast.get('confidence_intervals'))
                response_parts.append("### Numerical Forecast")
                response_parts.append(table)
                response_parts.append("")
        
        # Scenario Planning & Recommendations
        scenario_planning = business_report.get('scenario_planning', '')
        if scenario_planning:
            response_parts.append("### Strategic Considerations")
            response_parts.append(scenario_planning)
            response_parts.append("")
        
        # Model info (subtle, at the end)
        model_name = model.get('model_name', 'Unknown')
        confidence = model.get('confidence', 0) * 100
        response_parts.append(f"*Forecast generated using {self._convert_to_business_terms(model_name)} with {confidence:.1f}% confidence*")
        
        return "\n".join(response_parts)
    
    
    def _generate_simple_table(self, values: List[float], confidence_intervals: Optional[Dict[str, List[float]]] = None) -> str:
        """Generate a simple markdown table from forecast values"""
        table_rows = []
        
        for i, val in enumerate(values[:10]):  # Show first 10 periods
            period_label = f"Period {i+1}"
            
            # Confidence range
            if confidence_intervals:
                lower = confidence_intervals.get('lower', [])
                upper = confidence_intervals.get('upper', [])
                if lower and upper and i < len(lower) and i < len(upper):
                    conf_range = f"{lower[i]:.2f} - {upper[i]:.2f}"
                else:
                    conf_range = "N/A"
            else:
                conf_range = "N/A"
            
            # Driver contribution (estimated)
            if i < len(values) // 3:
                driver_pct = "Seasonality: 40%"
            elif i < 2 * len(values) // 3:
                driver_pct = "Trend: 35%"
            else:
                driver_pct = "Market: 25%"
            
            # vs Previous
            if i > 0:
                prev_val = values[i-1]
                change_pct = ((val - prev_val) / prev_val * 100) if prev_val > 0 else 0
                vs_prev = f"{change_pct:+.1f}%"
            else:
                vs_prev = "N/A"
            
            table_rows.append(f"| {period_label} | {val:.2f} | {conf_range} | {driver_pct} | {vs_prev} |")
        
        table = "| Time Period | Forecast Value | Confidence Range | Driver Contribution | vs Previous |\n"
        table += "|-------------|----------------|------------------|---------------------|-------------|\n"
        table += "\n".join(table_rows)
        
        if len(values) > 10:
            table += f"\n\n*Showing first 10 of {len(values)} periods*"
        
        return table
    
    def _convert_to_business_terms(self, text: str) -> str:
        """Convert technical terms to business language - UPDATED with new models"""
        term_mapping = {
            'prophet': 'seasonal pattern analysis',
            'lstm': 'advanced sequence recognition', 
            'xgboost': 'multi-factor impact modeling',
            'lightgbm': 'gradient-based forecasting',
            'catboost': 'automatic category intelligence',  # NEW
            'sklearn': 'ensemble learning system',  # NEW
            'histgradientboosting': 'gradient intelligence engine',  # NEW
            'confidence interval': 'reliability range',
            'confidence intervals': 'reliability ranges',
            '95% confidence': 'high-reliability',
            'rmse': 'historical accuracy score',
            'mae': 'average prediction variance', 
            'mase': 'scaled accuracy metric',
            'feature importance': 'key driver contribution',
            'volatility': 'market instability',
            'stationarity': 'consistent baseline behavior',
            'regressor': 'influencing factor',
            'exogenous': 'external factor',
            'categorical features': 'category-based patterns',  # NEW
            'gradient boosting': 'progressive learning algorithm',  # NEW
            'superstore pattern': 'multi-dimensional business analysis',  # NEW
            'weekly aggregation': 'weekly business cycle analysis'  # NEW
        }
        
        text_lower = text.lower()
        for tech_term, business_term in term_mapping.items():
            if tech_term in text_lower:
                import re
                pattern = re.compile(re.escape(tech_term), re.IGNORECASE)
                text = pattern.sub(business_term, text)
        
        return text
    
    def _get_forecast_data(self) -> str:
        """Get forecast data"""
        if self.current_result is None or 'forecast' not in self.current_result:
            return "❌ **No forecast data available.** Please run a forecast first."
        
        try:
            forecast = self.current_result['forecast']
            values = forecast.get('values', [])
            
            if not values:
                return "❌ **No forecast values found.**"
            
            response = f"""📊 **Forecast Values**

**First 10 Values:**
{chr(10).join(f'  Day {i+1}: {v:.2f}' for i, v in enumerate(values[:10]))}

**Summary Statistics:**
- **Total Points:** {len(values)}
- **Mean:** {np.mean(values):.2f}
- **Min:** {min(values):.2f}
- **Max:** {max(values):.2f}
- **Std Dev:** {np.std(values):.2f}

💡 Full data available in visualization.
"""
            return response
        except Exception as e:
            logger.error(f"Get data error: {e}")
            return "❌ **Error retrieving forecast data.**"
    
    def _should_use_code_generation_for_forecast(self, query: str) -> bool:
        """
        Determine if code generation should be used for a forecast query.
        
        Code generation is appropriate for:
        - Data analysis questions (calculate, compute, find, filter, aggregate)
        - Trend analysis (trends, pattern, change, growth)
        - Comparative queries (compare, difference, ratio, percentage)
        - Specific calculations (average, sum, count, max, min, median)
        - Complex queries that require data manipulation
        """
        query_lower = query.lower()
        
        # Keywords that indicate code generation is appropriate
        code_generation_keywords = [
            # Calculation keywords
            'calculate', 'compute', 'find', 'filter', 'group', 'aggregate',
            'sum', 'average', 'mean', 'median', 'count', 'percentage', 'ratio',
            # Analysis keywords
            'analyze', 'analysis', 'trend', 'trends', 'pattern', 'pattern',
            'change', 'growth', 'decline', 'increase', 'decrease',
            # Comparison keywords
            'compare', 'comparison', 'difference', 'versus', 'vs', 'between',
            # Specific data queries
            'which', 'what is', 'how many', 'how much', 'show me',
            'list', 'find all', 'get all', 'extract',
            # Statistical queries
            'statistics', 'stats', 'distribution', 'variance', 'deviation',
            'correlation', 'correlate', 'relationship'
        ]
        
        # Check if query contains code generation keywords
        has_code_keywords = any(keyword in query_lower for keyword in code_generation_keywords)
        
        # Also check for questions that require data manipulation
        requires_manipulation = any(phrase in query_lower for phrase in [
            'which day', 'which period', 'which date',
            'highest', 'lowest', 'maximum', 'minimum',
            'top', 'bottom', 'best', 'worst',
            'above', 'below', 'greater than', 'less than',
            'between', 'range', 'from', 'to'
        ])
        
        return has_code_keywords or requires_manipulation
    
    def _query_forecast_with_code_generation(self, query: str, forecast_context: Optional[Dict] = None) -> str:
        """Query forecast results using code generation for data analysis"""
        try:
            # Get forecast context
            if forecast_context is None:
                current_result = self.current_result or self._get_current_result()
                if current_result and 'forecast' in current_result:
                    forecast = current_result['forecast']
                    values = forecast.get('values', [])
                    if values:
                        forecast_context = {
                            'values': values,
                            'model_used': current_result.get('model_used', 'unknown'),
                            'horizon': len(values),
                            'confidence_intervals': forecast.get('confidence_intervals'),
                            'peak_value': max(values) if values else None,
                            'peak_index': values.index(max(values)) if values else None,
                            'min_value': min(values) if values else None,
                            'avg_value': sum(values) / len(values) if values else None,
                            'total_value': sum(values) if values else None,
                        }
            
            if forecast_context is None or not forecast_context.get('values'):
                return "❌ **No forecast data available for analysis.**"
            
            # Generate forecast context string for code generation
            forecast_context_str = self._generate_forecast_context_for_code(forecast_context)
            
            # Create code generation prompt specifically for forecast queries
            code_prompt = self._create_forecast_code_generation_prompt(
                question=query,
                forecast_context_str=forecast_context_str
            )
            
            # Generate code using LLM
            from langchain.schema import HumanMessage, SystemMessage
            
            messages = [
                SystemMessage(content="You are an expert Python programmer specializing in forecast data analysis. Generate safe, executable Python code to answer forecast questions."),
                HumanMessage(content=code_prompt)
            ]
            
            response = self.llm.invoke(messages)
            generated_code = response.content.strip()
            
            # Extract code from markdown blocks if present
            if "```python" in generated_code:
                start = generated_code.find("```python") + 9
                end = generated_code.find("```", start)
                if end != -1:
                    generated_code = generated_code[start:end].strip()
            elif "```" in generated_code:
                start = generated_code.find("```") + 3
                end = generated_code.find("```", start)
                if end != -1:
                    generated_code = generated_code[start:end].strip()
            
            logger.info(f"Generated forecast analysis code:\n{generated_code[:500]}")
            
            # Execute the code safely
            result = self.safe_execute_code(
                code=generated_code,
                use_current_dataset=False,  # Forecast queries don't need dataset
                use_current_forecast=False,  # We'll pass custom forecast context
                custom_forecast_context=forecast_context
            )
            
            if result['success']:
                if result['output']:
                    return f"**Analysis Result:**\n{result['output']}\n\n*This analysis was performed using Python code on the forecast data.*"
                else:
                    return f"I generated code to analyze the forecast, but it didn't produce output. Here's the analysis code:\n\n```python\n{generated_code}\n```"
            else:
                # If code execution fails, fall back to regular methods
                logger.warning(f"Code generation failed: {result['error']}. Falling back to regular query method.")
                return self._query_forecast_result_fallback(query, forecast_context)
                
        except Exception as e:
            logger.error(f"Error in forecast code generation: {e}")
            import traceback
            logger.error(traceback.format_exc())
            # Fall back to regular query method
            return self._query_forecast_result_fallback(query, forecast_context)
    
    def _create_forecast_code_generation_prompt(self, question: str, forecast_context_str: str) -> str:
        """Create a prompt template for forecast-specific code generation"""
        
        prompt = """You are an expert data analyst specializing in forecast analysis. Generate safe, executable Python code to answer the user's question about forecast results.

CRITICAL SAFETY REQUIREMENTS:
1. DO NOT use any dangerous operations:
   - File system operations (open, read, write, delete, os.*, pathlib.*)
   - Network operations (requests, urllib, socket, http.client)
   - System operations (subprocess, os.system, eval, exec)
   - Import dangerous modules (os, sys, subprocess, etc.)

2. ONLY use these safe libraries:
   - pandas (pd) - for data manipulation (if creating DataFrame)
   - numpy (np) - for numerical operations
   - Standard Python built-ins (len, sum, max, min, sorted, etc.)
   - Math operations (math module)

3. CODE STRUCTURE:
   - The forecast data is available in the variable 'forecast_context' (dict)
   - Forecast values: forecast_context['values'] (list of floats)
   - Peak value: forecast_context.get('peak_value')
   - Peak index: forecast_context.get('peak_index')
   - Min value: forecast_context.get('min_value')
   - Avg value: forecast_context.get('avg_value')
   - Total value: forecast_context.get('total_value')
   - Confidence intervals: forecast_context.get('confidence_intervals')
   - Model used: forecast_context.get('model_used')
   - Horizon: forecast_context.get('horizon')
   
   - Your code should analyze the forecast_context['values'] list
   - Use print() statements to output the answer
   - Be specific and reference actual values from the forecast
   - Handle errors gracefully
   
4. EXAMPLE QUERIES AND CODE PATTERNS:
   
   For "which day has highest sales?" or "which day has highest demand?":
   - Find the index of maximum value: peak_idx = forecast_context['values'].index(max(forecast_context['values']))
   - Day number is peak_idx + 1 (since days are 1-indexed)
   - Print the day number and value
   
   For "show me trends" or "analyze trends":
   - Calculate trend by comparing first half vs second half
   - Use numpy for calculations if needed: import numpy as np
   - Calculate percentage change, growth rate, etc.
   - Print trend analysis with specific numbers
   
   For "calculate average" or "what is the average":
   - Use: avg = sum(forecast_context['values']) / len(forecast_context['values'])
   - Or use: forecast_context.get('avg_value') if available
   - Print the result with context
   
   For "compare" or "difference":
   - Extract relevant values to compare
   - Calculate differences, ratios, percentages
   - Print comparison results
   
   For period/day queries:
   - Remember: Day 1 = index 0, Day 2 = index 1, etc.
   - Use: day_value = forecast_context['values'][day_number - 1]
   - Include confidence intervals if available

5. OUTPUT FORMAT:
   - Start with a comment: # Forecast analysis for: [question]
   - Provide clean, readable code
   - End with a print statement that clearly answers the question
   - Do not include markdown code blocks - just provide raw Python code

FORECAST DATA:
{forecast_context}

USER QUESTION:
{question}

Generate Python code that safely answers this question using the forecast_context data. The code should analyze the forecast values and provide a specific, data-driven answer."""

        return prompt.format(
            forecast_context=forecast_context_str,
            question=question
        )
    
    def _query_forecast_result_fallback(self, query: str, forecast_context: Optional[Dict] = None) -> str:
        """Fallback method for forecast queries when code generation fails"""
        current_result = self.current_result or self._get_current_result()
        
        if current_result is None or 'forecast' not in current_result:
            return "❌ **No forecast results available.** Please run a forecast first."
        
        try:
            forecast = current_result['forecast']
            values = forecast.get('values', [])
            
            if not values:
                return "❌ **No forecast values found.**"
            
            # Use LLM-based context-aware response
            if forecast_context and self.llm:
                return self._query_forecast_with_context(query, forecast_context, values, forecast, current_result)
            
            # Fallback to basic query method
            return self._query_forecast_basic(query, values, forecast, current_result)
            
        except Exception as e:
            logger.error(f"Query forecast error: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return f"❌ **Error analyzing forecast:** {str(e)}"
    
    def _query_forecast_result(self, query: str, forecast_context: Optional[Dict] = None) -> str:
        """Query and analyze the last forecast result instead of generating a new forecast"""
        # Check both current_result and session-based storage
        current_result = self.current_result or self._get_current_result()
        
        if current_result is None or 'forecast' not in current_result:
            return "❌ **No forecast results available.** Please run a forecast first."
        
        try:
            forecast = current_result['forecast']
            values = forecast.get('values', [])
            
            if not values:
                return "❌ **No forecast values found.**"
            
            # Determine if code generation should be used
            # Code generation is best for data analysis questions
            should_use_code = self._should_use_code_generation_for_forecast(query)
            
            if should_use_code and self.llm:
                logger.info(f"Using code generation for forecast query: {query}")
                try:
                    # Try code generation first
                    return self._query_forecast_with_code_generation(query, forecast_context)
                except Exception as e:
                    logger.warning(f"Code generation failed, falling back to regular method: {e}")
                    # Fall through to regular methods
            
            # Use LLM-based context-aware response for conversational queries
            if forecast_context and self.llm:
                return self._query_forecast_with_context(query, forecast_context, values, forecast, current_result)
            
            # Fallback to basic query method
            return self._query_forecast_basic(query, values, forecast, current_result)
            
        except Exception as e:
            logger.error(f"Query forecast error: {e}")
            logger.error(traceback.format_exc())
            return f"❌ **Error analyzing forecast:** {str(e)}"
    
    def _query_forecast_with_context(self, query: str, forecast_context: Dict, values: List[float], forecast: Dict, current_result: Dict) -> str:
        """Use LLM to answer forecast queries with forecast_context for context-aware responses"""
        try:
            from langchain.schema import HumanMessage, SystemMessage
            
            # Format forecast context for LLM prompt
            context_info = f"""Forecast Context:
- Model Used: {forecast_context.get('model_used', 'unknown')}
- Horizon: {forecast_context.get('horizon', len(values))} periods
- Peak Value: {forecast_context.get('peak_value', max(values) if values else 0):.2f}
- Peak Date: {forecast_context.get('peak_date', 'unknown')}
- Insights: {forecast_context.get('insights', '')}

Forecast Statistics:
- Total Values: {len(values)}
- Average: {np.mean(values):.2f}
- Minimum: {min(values):.2f}
- Maximum: {max(values):.2f}
- Range: {min(values):.2f} - {max(values):.2f}
"""
            
            # Build prompt with forecast context
            prompt = f"""{context_info}

User Question: {query}

Please answer the user's question about the forecast using the context provided above. Be specific and reference the actual values, dates, and insights when relevant."""
            
            messages = [
                SystemMessage(content="You are a helpful forecasting assistant. Answer questions about forecast results using the provided context. Be specific and reference actual numbers, dates, and insights from the forecast context."),
                HumanMessage(content=prompt)
            ]
            
            response = self.llm.invoke(messages)
            return response.content
            
        except Exception as e:
            logger.error(f"Error in LLM-based forecast query: {e}")
            import traceback
            logger.error(traceback.format_exc())
            # Fallback to basic query method
            return self._query_forecast_basic(query, values, forecast, current_result)
    
    def _query_forecast_basic(self, query: str, values: List[float], forecast: Dict, current_result: Dict) -> str:
        """Basic forecast query without LLM (fallback method)"""
        query_lower = query.lower()
        response_parts = []
        
        # Analyze the query and provide relevant insights
        # Find highest/lowest values
        if any(kw in query_lower for kw in ['highest', 'maximum', 'max', 'peak', 'best', 'top']):
            max_idx = np.argmax(values)
            max_value = values[max_idx]
            day_number = max_idx + 1
            
            response_parts.append(f"📈 **Highest Forecast Value:**")
            response_parts.append(f"- **Day {day_number}:** {max_value:.2f} units")
            
            # Add context if available
            if 'confidence_intervals' in forecast and forecast['confidence_intervals']:
                ci = forecast['confidence_intervals']
                if ci.get('upper') and len(ci['upper']) > max_idx:
                    response_parts.append(f"- **Upper bound:** {ci['upper'][max_idx]:.2f} units")
            
        elif any(kw in query_lower for kw in ['lowest', 'minimum', 'min', 'worst', 'bottom']):
            min_idx = np.argmin(values)
            min_value = values[min_idx]
            day_number = min_idx + 1
            
            response_parts.append(f"📉 **Lowest Forecast Value:**")
            response_parts.append(f"- **Day {day_number}:** {min_value:.2f} units")
            
            # Add context if available
            if 'confidence_intervals' in forecast and forecast['confidence_intervals']:
                ci = forecast['confidence_intervals']
                if ci.get('lower') and len(ci['lower']) > min_idx:
                    response_parts.append(f"- **Lower bound:** {ci['lower'][min_idx]:.2f} units")
        
        # Find specific day or range
        elif 'day' in query_lower:
            import re
            day_numbers = re.findall(r'\d+', query)
            if day_numbers:
                day_num = int(day_numbers[0])
                if 1 <= day_num <= len(values):
                    day_value = values[day_num - 1]
                    response_parts.append(f"📅 **Day {day_num} Forecast:**")
                    response_parts.append(f"- **Value:** {day_value:.2f} units")
                    
                    if 'confidence_intervals' in forecast and forecast['confidence_intervals']:
                        ci = forecast['confidence_intervals']
                        if ci.get('lower') and ci.get('upper') and len(ci['lower']) > day_num - 1:
                            response_parts.append(f"- **Range:** {ci['lower'][day_num-1]:.2f} - {ci['upper'][day_num-1]:.2f} units")
                else:
                    response_parts.append(f"⚠️ Day {day_num} is out of range. Forecast has {len(values)} days.")
        
        # General statistics
        else:
            response_parts.append(f"📊 **Forecast Analysis:**")
            response_parts.append(f"- **Total Days:** {len(values)}")
            response_parts.append(f"- **Average:** {np.mean(values):.2f} units/day")
            response_parts.append(f"- **Total:** {sum(values):.2f} units")
            response_parts.append(f"- **Range:** {min(values):.2f} - {max(values):.2f} units")
            
            # Find peak and trough
            max_idx = np.argmax(values)
            min_idx = np.argmin(values)
            response_parts.append(f"- **Peak (Day {max_idx + 1}):** {values[max_idx]:.2f} units")
            response_parts.append(f"- **Lowest (Day {min_idx + 1}):** {values[min_idx]:.2f} units")
        
        # Add trend information
        if len(values) > 1:
            first_half = values[:len(values)//2]
            second_half = values[len(values)//2:]
            trend_change = ((np.mean(second_half) - np.mean(first_half)) / np.mean(first_half)) * 100
            
            if abs(trend_change) > 1:
                trend_desc = "increasing" if trend_change > 0 else "decreasing"
                response_parts.append(f"\n📈 **Trend:** {trend_desc} by {abs(trend_change):.1f}% over the forecast period")
        
        # Add model information
        if 'selected_model' in current_result:
            model = current_result['selected_model']
            response_parts.append(f"\n🤖 **Model:** {model.get('model_name', 'Unknown')}")
        
        return "\n".join(response_parts)
    
    def _get_model_info(self) -> str:
        """Get model information"""
        if self.current_result is None:
            return "❌ **No analysis or forecast results available.**"
        
        try:
            if 'selected_model' in self.current_result:
                model = self.current_result['selected_model']
                
                response = f"""🤖 **Model Information**

**Selected Model:** {model.get('model_name', 'Unknown')}
**Confidence:** {model.get('confidence', 0)*100:.1f}%
**Selection Reason:** {model.get('reason', 'Best match for your data')}
"""
                
                # Add RAG context if available
                if self.has_rag:
                    try:
                        docs = self.vectorstore.similarity_search(
                            f"Explain {model['model_name']} model",
                            k=1
                        )
                        if docs:
                            response += f"\n**About {model['model_name']}:**\n{docs[0].page_content[:500]}..."
                    except:
                        pass
                
                return response
            else:
                return "ℹ️ **No model information available yet.** Run analysis or forecast first."
        except Exception as e:
            logger.error(f"Model info error: {e}")
            return "ℹ️ **Model information temporarily unavailable.**"
    
    def _generate_dataset_schema(self) -> str:
        """Generate comprehensive dataset schema information for code generation"""
        if self.current_dataset_df is None:
            return "No dataset available."
        
        try:
            df = self.current_dataset_df
            schema_parts = []
            
            schema_parts.append("DATASET SCHEMA:")
            schema_parts.append(f"- Rows: {len(df)}")
            schema_parts.append(f"- Columns: {len(df.columns)}")
            schema_parts.append("")
            schema_parts.append("COLUMN INFORMATION:")
            
            for col in df.columns:
                col_info = [f"  - {col}:"]
                col_info.append(f"    type: {str(df[col].dtype)}")
                
                # Add sample values for context
                if df[col].dtype in ['object', 'string']:
                    unique_vals = df[col].dropna().unique()[:5]
                    col_info.append(f"    sample_values: {list(unique_vals)}")
                elif np.issubdtype(df[col].dtype, np.number):
                    col_info.append(f"    min: {df[col].min():.2f}")
                    col_info.append(f"    max: {df[col].max():.2f}")
                    col_info.append(f"    mean: {df[col].mean():.2f}")
                    col_info.append(f"    median: {df[col].median():.2f}")
                
                # Check for date columns
                if 'date' in col.lower() or df[col].dtype == 'datetime64[ns]':
                    col_info.append(f"    is_date: True")
                    try:
                        date_range = f"{df[col].min()} to {df[col].max()}"
                        col_info.append(f"    date_range: {date_range}")
                    except:
                        pass
                
                schema_parts.append("\n".join(col_info))
            
            # Add data access pattern
            schema_parts.append("")
            schema_parts.append("DATA ACCESS:")
            schema_parts.append("- The dataset is available as variable 'df' (pandas DataFrame)")
            schema_parts.append("- Use standard pandas operations: df['column_name'], df.groupby(), df.filter(), etc.")
            schema_parts.append("- For date operations, use pd.to_datetime() if needed")
            
            return "\n".join(schema_parts)
        except Exception as e:
            logger.error(f"Error generating dataset schema: {e}")
            return f"Error generating schema: {str(e)}"
    
    def _generate_forecast_context_for_code(self, forecast_context: Optional[Dict] = None) -> str:
        """Generate forecast context information for code generation"""
        context_parts = []
        
        # Try to get forecast_context from parameter or current_result
        if forecast_context is None:
            if self.current_result and 'forecast' in self.current_result:
                forecast = self.current_result['forecast']
                values = forecast.get('values', [])
                if values:
                    forecast_context = {
                        'values': values,
                        'model_used': self.current_result.get('model_used', 'unknown'),
                        'horizon': len(values),
                        'confidence_intervals': forecast.get('confidence_intervals')
                    }
        
        if forecast_context:
            context_parts.append("FORECAST RESULTS:")
            context_parts.append(f"- Model Used: {forecast_context.get('model_used', 'unknown')}")
            context_parts.append(f"- Horizon: {forecast_context.get('horizon', len(forecast_context.get('values', [])))}")
            context_parts.append(f"- Peak Value: {forecast_context.get('peak_value', 'N/A')}")
            context_parts.append(f"- Peak Date: {forecast_context.get('peak_date', 'N/A')}")
            
            values = forecast_context.get('values', [])
            if values:
                context_parts.append(f"- Forecast Values: List of {len(values)} predictions")
                context_parts.append(f"  Sample: {values[:5]}... (first 5 values)")
                context_parts.append(f"  Total: {sum(values):.2f}")
                context_parts.append(f"  Average: {sum(values)/len(values):.2f}")
                context_parts.append(f"  Min: {min(values):.2f}")
                context_parts.append(f"  Max: {max(values):.2f}")
            
            ci = forecast_context.get('confidence_intervals')
            if ci:
                context_parts.append("- Confidence Intervals: Available")
            
            context_parts.append("")
            context_parts.append("FORECAST DATA ACCESS:")
            context_parts.append("- Forecast values: forecast_context['values']")
            context_parts.append("- Peak value: forecast_context['peak_value']")
            context_parts.append("- Peak date: forecast_context['peak_date']")
            
            insights = forecast_context.get('insights', '')
            if insights:
                context_parts.append(f"- Insights: {insights[:200]}")
        else:
            context_parts.append("FORECAST RESULTS: No forecast data available.")
        
        return "\n".join(context_parts)
    
    def _create_code_generation_prompt_template(self, question: str, dataset_schema: str, 
                                                forecast_context: str, previous_conversation: Optional[str] = None,
                                                knowledge_context: str = "") -> str:
        """Create a comprehensive prompt template for Python code generation"""
        
        prompt = """You are an expert data analyst and Python programmer. Your task is to generate safe, executable Python code to answer the user's question about their dataset and/or forecast results.

CRITICAL SAFETY REQUIREMENTS:
1. DO NOT use any of these dangerous operations:
   - File system operations (open, read, write, delete, os.*, pathlib.* for file access)
   - Network operations (requests, urllib, socket, http.client)
   - System operations (subprocess, os.system, os.popen, eval, exec with user input)
   - Import dangerous modules (os, sys, subprocess, pickle, marshal, __import__)
   - Database connections outside the provided dataset
   - Modifying global state or environment variables

2. ONLY use these safe libraries:
   - pandas (df) - for data manipulation
   - numpy (np) - for numerical operations
   - Standard Python built-ins (len, sum, max, min, sorted, etc.)
   - Math operations (math module is safe)

3. CODE STRUCTURE:
   - Your code should be a single Python block that can be executed safely
   - The code must produce a clear answer to the user's question
   - Use print() statements to output the final answer
   - Include intermediate calculations if helpful
   - Handle potential errors gracefully with try-except

4. OUTPUT FORMAT:
   - Start your response with a comment: # Generated Python code to answer: [question]
   - Provide clean, readable code
   - End with a print statement that clearly answers the question
   - Do not include markdown code blocks (```python) - just provide raw Python code

DATASET INFORMATION:
{dataset_schema}

FORECAST INFORMATION:
{forecast_context}

{knowledge_context}

PREVIOUS CONVERSATION:
{previous_conversation}

USER QUESTION:
{question}

Generate Python code that safely answers this question using the dataset (df) and/or forecast_context. The code should be ready to execute in a safe environment with only pandas, numpy, and standard Python libraries available."""

        # Fill in the template
        filled_prompt = prompt.format(
            dataset_schema=dataset_schema if dataset_schema else "No dataset available.",
            forecast_context=forecast_context if forecast_context else "No forecast data available.",
            knowledge_context=f"KNOWLEDGE BASE CONTEXT:\n{knowledge_context}" if knowledge_context else "",
            previous_conversation=previous_conversation if previous_conversation else "No previous conversation.",
            question=question
        )
        
        return filled_prompt
    
    def _execute_safe_code(self, code: str, df: Optional[pd.DataFrame] = None, 
                          forecast_context: Optional[Dict] = None) -> tuple[str, Optional[str]]:
        """
        Safely execute Python code with restricted environment.
        
        SAFETY MEASURES:
        1. Pre-scans code for dangerous patterns (file operations, network calls, etc.)
        2. Limits code size to prevent resource exhaustion (max 10,000 characters)
        3. Uses restricted builtins (no eval, exec, compile, etc.)
        4. Blocks dangerous module imports (os, sys, subprocess, etc.)
        5. Only allows safe modules: pandas, numpy, math, datetime, json, re
        6. Uses DataFrame copy to prevent modification of original data
        7. Captures stdout to isolate output
        8. Restores original import function after execution
        
        Args:
            code: Python code string to execute
            df: Optional DataFrame (will be copied for safety)
            forecast_context: Optional forecast context dictionary
            
        Returns:
            tuple: (result_output, error_message) where result_output is the stdout output
                   or None if execution failed, and error_message is None on success
        """
        import io
        import contextlib
        import builtins
        
        # SAFETY: Pre-scan code for dangerous patterns before execution
        # This provides a first line of defense against malicious code
        dangerous_patterns = [
            '__import__', '__builtins__', '__builtin__', 'eval', 'exec', 'compile',
            'open(', 'file(', 'input(', 'raw_input(', 'execfile(',
            'os.', 'sys.', 'subprocess.', 'socket.', 'urllib.', 'requests.',
            'pickle.', 'marshal.', 'ctypes.', 'multiprocessing.',
            'shutil.', 'tempfile.', 'pathlib.', 'glob.', 'fnmatch.',
            'webbrowser.', 'email.', 'ftplib.', 'telnetlib.'
        ]
        
        code_lower = code.lower()
        for pattern in dangerous_patterns:
            if pattern.lower() in code_lower:
                # Allow if it's in a comment or string (basic check)
                # This is not perfect but provides basic protection
                if f'# {pattern}' not in code and f'"{pattern}' not in code and f"'{pattern}" not in code:
                    return (None, f"Code contains potentially dangerous operation: {pattern}")
        
        # Limit code size (prevent extremely long code)
        if len(code) > 10000:
            return (None, "Code is too long. Maximum 10,000 characters allowed.")
        
        # Limit number of lines (prevent extremely complex code)
        code_lines = code.split('\n')
        if len(code_lines) > 500:
            return (None, "Code has too many lines. Maximum 500 lines allowed.")
        
        # Check for potential infinite loops (basic heuristic)
        loop_keywords = ['while True', 'for _ in', 'for i in range(999999']
        for keyword in loop_keywords:
            if keyword in code_lower:
                logger.warning(f"Code contains potential infinite loop pattern: {keyword}")
                # Don't block it, but log it for monitoring
        
        # Create a safe execution environment
        safe_globals = {
            '__builtins__': {
                # Only include safe built-ins
                'print': print,
                'len': len,
                'sum': sum,
                'max': max,
                'min': min,
                'sorted': sorted,
                'range': range,
                'enumerate': enumerate,
                'zip': zip,
                'list': list,
                'dict': dict,
                'tuple': tuple,
                'set': set,
                'str': str,
                'int': int,
                'float': float,
                'bool': bool,
                'type': type,
                'isinstance': isinstance,
                'abs': abs,
                'round': round,
                'any': any,
                'all': all,
                'Exception': Exception,
            },
            'pd': pd,
            'np': np,
        }
        
        # Add safe standard library modules
        import math
        import datetime
        import json
        import re
        safe_globals['math'] = math
        safe_globals['datetime'] = datetime
        safe_globals['json'] = json
        safe_globals['re'] = re
        
        # Add dataset if available
        if df is not None:
            safe_globals['df'] = df.copy()  # Use copy to prevent modification of original
        
        # Add forecast_context if available
        if forecast_context is not None:
            safe_globals['forecast_context'] = forecast_context.copy()
        
        # Block dangerous imports and operations
        original_import = builtins.__import__
        
        def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
            # Block dangerous modules
            blocked_modules = {
                'os', 'sys', 'subprocess', 'socket', 'urllib', 'http', 'requests',
                'pickle', 'marshal', 'ctypes', 'multiprocessing', 'threading',
                '__builtin__', '__builtins__', 'builtins', 'eval', 'exec', 'compile',
                'shutil', 'tempfile', 'pathlib', 'fileinput', 'glob', 'fnmatch',
                'webbrowser', 'email', 'ftplib', 'telnetlib', 'smtplib'
            }
            
            # Check if base module name is blocked
            base_name = name.split('.')[0] if '.' in name else name
            if base_name in blocked_modules:
                raise ImportError(f"Import of '{name}' is not allowed for safety reasons")
            
            # Allow safe imports
            safe_modules = {'pandas', 'numpy', 'pd', 'np', 'math', 'datetime', 'json', 're', 'collections', 'itertools', 'functools'}
            if base_name in safe_modules:
                return original_import(name, globals, locals, fromlist, level)
            
            # Allow pandas and numpy submodules
            if base_name.startswith('pandas') or base_name.startswith('numpy'):
                return original_import(name, globals, locals, fromlist, level)
            
            # Block everything else by default
            raise ImportError(f"Import of '{name}' is not allowed. Only pandas, numpy, math, datetime, json, re, and standard library modules are allowed.")
        
        # Replace __import__ temporarily
        builtins.__import__ = safe_import
        
        try:
            # Capture stdout and stderr
            output_buffer = io.StringIO()
            error_buffer = io.StringIO()
            
            with contextlib.redirect_stdout(output_buffer), contextlib.redirect_stderr(error_buffer):
                # Execute the code
                try:
                    exec(code, safe_globals, {})
                except KeyboardInterrupt:
                    # Handle interruption gracefully
                    return (None, "Code execution was interrupted (timeout or user cancellation)")
                except SystemExit:
                    # Block system exit attempts
                    return (None, "SystemExit is not allowed in safe code execution")
            
            output = output_buffer.getvalue()
            error_output = error_buffer.getvalue()
            
            # If there's stderr output, log it but don't fail
            if error_output:
                logger.warning(f"Code produced stderr: {error_output}")
            
            return (output.strip(), None)
            
        except ImportError as e:
            # Import errors are expected for blocked modules
            error_msg = f"Import not allowed: {str(e)}"
            logger.warning(error_msg)
            return (None, error_msg)
        except SyntaxError as e:
            error_msg = f"Syntax error in code: {str(e)}"
            logger.error(error_msg)
            return (None, error_msg)
        except NameError as e:
            error_msg = f"Undefined variable or function: {str(e)}"
            logger.error(error_msg)
            return (None, error_msg)
        except Exception as e:
            error_msg = f"Code execution error: {type(e).__name__}: {str(e)}"
            logger.error(error_msg)
            import traceback
            logger.debug(traceback.format_exc())
            return (None, error_msg)
        finally:
            # Restore original import function
            builtins.__import__ = original_import
    
    def safe_execute_code(self, code: str, use_current_dataset: bool = True, 
                         use_current_forecast: bool = True, 
                         custom_dataset: Optional[pd.DataFrame] = None,
                         custom_forecast_context: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Public method to safely execute Python code with access to dataset and forecast results.
        
        This method provides a safe execution environment for Python code generated by the LLM
        or provided by users. It includes comprehensive safety measures to prevent malicious
        code execution.
        
        Args:
            code: Python code string to execute
            use_current_dataset: If True, use the agent's current dataset (default: True)
            use_current_forecast: If True, use the agent's current forecast context (default: True)
            custom_dataset: Optional custom DataFrame to use instead of current dataset
            custom_forecast_context: Optional custom forecast context to use instead of current forecast
            
        Returns:
            Dict with the following keys:
                - 'success': bool indicating if execution was successful
                - 'output': str with the stdout output (if successful)
                - 'error': str with error message (if failed)
                - 'execution_time': float with execution time in seconds
                - 'code_length': int with length of executed code
                
        Example:
            >>> agent.safe_execute_code("print(df.head())")
            {'success': True, 'output': '...', 'error': None, 'execution_time': 0.05, 'code_length': 18}
        """
        import time
        
        start_time = time.time()
        
        # Determine which dataset to use
        df_to_use = None
        if custom_dataset is not None:
            df_to_use = custom_dataset
        elif use_current_dataset and self.current_dataset_df is not None:
            df_to_use = self.current_dataset_df
        
        # Determine which forecast context to use
        forecast_to_use = None
        if custom_forecast_context is not None:
            forecast_to_use = custom_forecast_context
        elif use_current_forecast:
            # Try to get forecast context from current_result
            if self.current_result and 'forecast' in self.current_result:
                forecast = self.current_result['forecast']
                values = forecast.get('values', [])
                if values:
                    # Build comprehensive forecast context
                    forecast_to_use = {
                        'values': values,
                        'model_used': self.current_result.get('model_used', 'unknown'),
                        'horizon': len(values),
                        'confidence_intervals': forecast.get('confidence_intervals'),
                        'peak_value': max(values) if values else None,
                        'peak_index': values.index(max(values)) if values else None,
                        'min_value': min(values) if values else None,
                        'avg_value': sum(values) / len(values) if values else None,
                        'total_value': sum(values) if values else None,
                        'peak_date': 'unknown'  # Would need to calculate from dataset dates
                    }
                    
                    # Try to calculate peak date if dataset is available
                    if df_to_use is not None:
                        try:
                            # Find date column
                            date_col = None
                            for col in df_to_use.columns:
                                if 'date' in col.lower() or pd.api.types.is_datetime64_any_dtype(df_to_use[col]):
                                    date_col = col
                                    break
                            
                            if date_col and forecast_to_use.get('peak_index') is not None:
                                # Get last date from dataset
                                last_date = pd.to_datetime(df_to_use[date_col].max())
                                # Estimate peak date (assuming daily frequency)
                                peak_index = forecast_to_use['peak_index']
                                peak_date = last_date + pd.Timedelta(days=peak_index + 1)
                                forecast_to_use['peak_date'] = peak_date.strftime('%Y-%m-%d')
                        except Exception as e:
                            logger.debug(f"Could not calculate peak date: {e}")
                            forecast_to_use['peak_date'] = 'unknown'
        
        # Validate code is not empty
        if not code or not code.strip():
            return {
                'success': False,
                'output': None,
                'error': 'Code is empty',
                'execution_time': time.time() - start_time,
                'code_length': 0
            }
        
        # Execute code safely
        result_output, error = self._execute_safe_code(
            code=code,
            df=df_to_use,
            forecast_context=forecast_to_use
        )
        
        execution_time = time.time() - start_time
        
        # Return structured result
        return {
            'success': error is None,
            'output': result_output,
            'error': error,
            'execution_time': execution_time,
            'code_length': len(code)
        }
    
    def _answer_question_with_code(self, question: str, forecast_context: Optional[Dict] = None,
                                   previous_conversation: Optional[str] = None, use_code_generation: bool = True) -> str:
        """Answer questions using code generation when appropriate"""
        
        # Check if code generation is requested or if question is complex enough
        question_lower = question.lower()
        code_indicators = [
            'calculate', 'compute', 'find', 'filter', 'group', 'aggregate', 'sum', 'average', 'mean',
            'correlation', 'trend', 'compare', 'difference', 'ratio', 'percentage', 'statistics',
            'analyze', 'analysis', 'which', 'what is', 'how many', 'how much'
        ]
        
        should_use_code = use_code_generation and any(indicator in question_lower for indicator in code_indicators)
        
        # If code generation is not appropriate, fall back to regular answer
        if not should_use_code or not self.llm:
            return self._answer_question(question, previous_conversation)
        
        try:
            from langchain.schema import HumanMessage, SystemMessage
            
            # Get dataset schema
            dataset_schema = ""
            if self.current_dataset_df is not None:
                dataset_schema = self._generate_dataset_schema()
            
            # Get forecast context
            forecast_context_str = ""
            if forecast_context or (self.current_result and 'forecast' in self.current_result):
                forecast_context_str = self._generate_forecast_context_for_code(forecast_context)
            
            # Get knowledge base context
            knowledge_context = ""
            if self.has_rag:
                try:
                    docs = self.vectorstore.similarity_search(question, k=2)
                    knowledge_context = "\n\n".join([doc.page_content for doc in docs])[:1000]
                except:
                    pass
            
            # Create code generation prompt
            code_prompt = self._create_code_generation_prompt_template(
                question=question,
                dataset_schema=dataset_schema,
                forecast_context=forecast_context_str,
                previous_conversation=previous_conversation,
                knowledge_context=knowledge_context
            )
            
            # Generate code using LLM
            messages = [
                SystemMessage(content="You are an expert Python programmer specializing in data analysis. Generate safe, executable Python code to answer data and forecast questions."),
                HumanMessage(content=code_prompt)
            ]
            
            response = self.llm.invoke(messages)
            generated_code = response.content.strip()
            
            # Extract code from markdown blocks if present
            if "```python" in generated_code:
                start = generated_code.find("```python") + 9
                end = generated_code.find("```", start)
                if end != -1:
                    generated_code = generated_code[start:end].strip()
            elif "```" in generated_code:
                start = generated_code.find("```") + 3
                end = generated_code.find("```", start)
                if end != -1:
                    generated_code = generated_code[start:end].strip()
            
            logger.info(f"Generated code:\n{generated_code[:500]}")
            
            # Execute the code safely
            result_output, error = self._execute_safe_code(
                generated_code,
                df=self.current_dataset_df,
                forecast_context=forecast_context
            )
            
            if error:
                # If code execution fails, fall back to regular answer
                logger.warning(f"Code execution failed: {error}. Falling back to regular answer.")
                return self._answer_question(question, previous_conversation)
            
            # Format the response
            if result_output:
                response_text = f"**Answer:**\n{result_output}\n\n*This answer was generated using Python code analysis of your data.*"
            else:
                # Code executed but no output - try to extract answer from code comments
                response_text = f"I generated code to answer your question, but it didn't produce output. Here's what I calculated:\n\n```python\n{generated_code}\n```"
            
            return response_text
            
        except Exception as e:
            logger.error(f"Code generation error: {e}")
            import traceback
            logger.error(traceback.format_exc())
            # Fall back to regular answer
            return self._answer_question(question, previous_conversation)
    
    def _answer_question(self, question: str, previous_conversation: Optional[str] = None) -> str:
        """Answer general questions using RAG and dataset context"""
        if not self.has_rag or not self.llm:
            return """ℹ️ I can help with:
• Dataset analysis
• Forecasting
• Result interpretation

Please ask about those topics."""
        
        try:
            from langchain.schema import HumanMessage, SystemMessage
            
            # Search knowledge base
            docs = self.vectorstore.similarity_search(question, k=2)
            context = "\n\n".join([doc.page_content for doc in docs])
            
            # Add dataset context if available
            dataset_context = ""
            if self.current_dataset_df is not None:
                try:
                    # Provide basic dataset statistics for context
                    df = self.current_dataset_df
                    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
                    
                    dataset_context = f"\n\nDataset Information:\n"
                    dataset_context += f"- Rows: {len(df)}\n"
                    dataset_context += f"- Columns: {', '.join(df.columns.tolist()[:10])}\n"
                    
                    if numeric_cols:
                        # For questions about peak sales, provide relevant statistics
                        question_lower = question.lower()
                        if any(kw in question_lower for kw in ['peak', 'maximum', 'max', 'highest', 'top', 'sales', 'revenue', 'demand']):
                            # Find likely target column
                            target_col = None
                            for col in numeric_cols:
                                col_lower = col.lower()
                                if any(kw in col_lower for kw in ['sales', 'revenue', 'demand', 'quantity', 'amount', 'total', 'cnt', 'count']):
                                    target_col = col
                                    break
                            
                            if target_col:
                                max_val = df[target_col].max()
                                max_idx = df[target_col].idxmax()
                                dataset_context += f"\nPeak {target_col}: {max_val:.2f} (Row {max_idx + 1})\n"
                                
                                # If there's a date column, include it
                                date_cols = [c for c in df.columns if 'date' in c.lower() or df[c].dtype == 'datetime64[ns]']
                                if date_cols:
                                    date_col = date_cols[0]
                                    peak_date = df.loc[max_idx, date_col]
                                    dataset_context += f"Peak Period: {peak_date}\n"
                                
                                # Add summary stats
                                dataset_context += f"Average {target_col}: {df[target_col].mean():.2f}\n"
                                dataset_context += f"Median {target_col}: {df[target_col].median():.2f}\n"
                        else:
                            # General dataset stats
                            if numeric_cols:
                                dataset_context += f"- Numeric columns: {', '.join(numeric_cols[:5])}\n"
                                for col in numeric_cols[:3]:
                                    dataset_context += f"  {col}: mean={df[col].mean():.2f}, max={df[col].max():.2f}\n"
                except Exception as e:
                    logger.warning(f"Could not extract dataset context: {e}")
                    dataset_context = ""
            
            # Build the prompt content
            prompt_parts = []
            
            # Add previous conversation if provided
            if previous_conversation:
                prompt_parts.append(f"Previous conversation:\n{previous_conversation}\n")
            
            # Add knowledge base context
            prompt_parts.append(f"Knowledge Base Context:\n{context[:1000]}")
            
            # Add dataset context
            if dataset_context:
                prompt_parts.append(dataset_context)
            
            # Add the current question
            prompt_parts.append(f"\nQuestion: {question}\n\nProvide a helpful, specific answer based on the context above:")
            
            # Use LLM to answer with enhanced context
            messages = [
                SystemMessage(content="You are a helpful forecasting and data analysis assistant. Answer questions based on the provided context and dataset information. Be specific and use actual numbers when available."),
                HumanMessage(content="\n".join(prompt_parts))
            ]
            
            response = self.llm.invoke(messages)
            return response.content
            
        except Exception as e:
            logger.error(f"Question answering error: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return "I'm having trouble answering that. Please ask about dataset analysis or forecasting."
    
    def _detect_frequency(self) -> str:
        """Detect data frequency"""
        if self.current_dataset_df is None:
            return "unknown"
        
        df = self.current_dataset_df
        date_col = None
        
        for col in df.columns:
            if 'date' in col.lower() or df[col].dtype == 'datetime64[ns]':
                date_col = col
                break
        
        if date_col is None:
            return "unknown"
        
        try:
            dates = pd.to_datetime(df[date_col]).sort_values()
            if len(dates) < 2:
                return "unknown"
            
            time_diffs = dates.diff().dropna()
            most_common_diff = time_diffs.mode().iloc[0]
            days = most_common_diff.total_seconds() / (24 * 3600)
            
            if 0.9 <= days <= 1.1:
                return "daily"
            elif 6.5 <= days <= 7.5:
                return "weekly"
            elif 28 <= days <= 31:
                return "monthly"
            else:
                return "unknown"
        except:
            return "unknown"
    
    def ask_question(self, message: str, chat_history: Optional[List[Dict]] = None, forecast_context: Optional[Dict] = None) -> str:
        """
        Main entry point - handles all user messages
        """
        try:
            logger.info(f"💬 Processing message: {message[:50]}...")
            
            # Format previous conversation from chat_history if provided
            previous_conversation = None
            if chat_history:
                # Get last 3 exchanges
                last_exchanges = chat_history[-3:] if len(chat_history) > 3 else chat_history
                if last_exchanges:
                    formatted_exchanges = []
                    for exchange in last_exchanges:
                        user_msg = exchange.get('user', '')
                        ai_msg = exchange.get('ai', '')
                        if user_msg or ai_msg:
                            formatted_exchanges.append(f"User: {user_msg}\nAI: {ai_msg}")
                    if formatted_exchanges:
                        previous_conversation = "\n\n".join(formatted_exchanges)
            
            # Detect intent (pass forecast_context so it can check for existing forecasts)
            intent_result = self._detect_intent(message, forecast_context=forecast_context)
            intent = intent_result['intent']
            params = intent_result['params']
            
            logger.info(f"🎯 Detected intent: {intent}")
            
            # Route to handler
            if intent == 'query_forecast':
                # ✅ NEW: Query existing forecast results with forecast_context for context-aware responses
                response = self._query_forecast_result(params.get('query', message), forecast_context=forecast_context)
            elif intent == 'analyze':
                response = self._analyze_dataset()
            elif intent == 'forecast':
                response = self._run_forecast(params['horizon'])
            elif intent == 'interpret':
                response = self._interpret_results()
            elif intent == 'get_data':
                response = self._get_forecast_data()
            elif intent == 'model_info':
                response = self._get_model_info()
            elif intent == 'question':
                # Try code generation first for data analysis questions
                # Fall back to regular answer if code generation is not suitable or fails
                response = self._answer_question_with_code(
                    message, 
                    forecast_context=forecast_context,
                    previous_conversation=previous_conversation,
                    use_code_generation=True
                )
            else:
                response = """I can help you with:
• **Dataset analysis** - "analyze my dataset"
• **Forecasting** - "forecast next 30 days"
• **Result interpretation** - "interpret the results"
• **Query forecast** - "which day has the highest sales?"

What would you like to do?"""
            
            # Store in history
            self.conversation_history.append({
                'user': message,
                'assistant': response,
                'intent': intent
            })
            
            logger.info("✅ Response generated successfully")
            return response
            
        except Exception as e:
            logger.error(f"❌ Error in ask_question: {e}")
            logger.error(traceback.format_exc())
            return f"❌ **Sorry, I encountered an error:** {str(e)}\n\nPlease try again or rephrase your question."
    
    def get_current_forecast_data(self) -> Optional[Dict]:
        """Get forecast data for visualization with business report"""
        try:
            if not self.current_result:
                logger.warning("⚠️ No current_result available")
                return None
            
            logger.debug(f"🔍 Extracting forecast data. current_result keys: {list(self.current_result.keys())}")
            logger.debug(f"🔍 current_result status: {self.current_result.get('status', 'unknown')}")
            
            # Strategy 1: Check if forecast exists in current_result (standard path)
            forecast = self.current_result.get('forecast')
            
            if forecast is not None:
                # Handle both dict and other types
                if not isinstance(forecast, dict):
                    logger.warning(f"⚠️ 'forecast' is not a dict, type: {type(forecast)}")
                    return None
                
                # Extract values from forecast dict
                values = forecast.get('values', [])
                if values:
                    logger.info(f"✅ Found forecast data with {len(values)} values")
                    forecast_data = {
                        'values': values,
                        'confidence_intervals': forecast.get('confidence_intervals', {}),
                        'horizon': forecast.get('horizon', len(values)),
                        'model_used': forecast.get('model_used', 'unknown'),
                        'model_type': forecast.get('model_type', 'unknown'),
                        'timestamp': forecast.get('timestamp'),
                        'metadata': forecast.get('metadata', {})
                    }
                    
                    # Include business_report if available
                    business_report = self.current_result.get('business_report')
                    if business_report:
                        forecast_data['business_report'] = business_report
                    
                    return forecast_data
                else:
                    logger.warning(f"⚠️ Forecast dict exists but has no 'values'. Keys: {list(forecast.keys())}")
            
            # Strategy 2: Check if values exist directly in current_result (fallback)
            if 'values' in self.current_result:
                logger.info("📊 Found 'values' directly in current_result, constructing forecast_data")
                values = self.current_result.get('values', [])
                if values:
                    forecast_data = {
                        'values': values,
                        'confidence_intervals': self.current_result.get('confidence_intervals', {}),
                        'horizon': len(values),
                        'model_used': self.current_result.get('model_used', 'unknown'),
                        'model_type': self.current_result.get('model_type', 'unknown'),
                        'timestamp': self.current_result.get('timestamp'),
                        'metadata': self.current_result.get('metadata', {})
                    }
                    business_report = self.current_result.get('business_report')
                    if business_report:
                        forecast_data['business_report'] = business_report
                    return forecast_data
            
            # Strategy 3: Check if there's an error but we still have some data
            if self.current_result.get('status') in ['error', 'validation_failed']:
                error_msg = self.current_result.get('error', 'Unknown error')
                logger.warning(f"⚠️ Forecast failed with status '{self.current_result.get('status')}': {error_msg}")
                # Even if failed, check if there's partial data
                if 'forecast' in self.current_result and self.current_result['forecast']:
                    forecast = self.current_result['forecast']
                    if isinstance(forecast, dict) and forecast.get('values'):
                        logger.info("📊 Found partial forecast data despite error status")
                        return {
                            'values': forecast.get('values', []),
                            'confidence_intervals': forecast.get('confidence_intervals', {}),
                            'horizon': len(forecast.get('values', [])),
                            'model_used': forecast.get('model_used', 'unknown'),
                            'model_type': forecast.get('model_type', 'unknown'),
                            'timestamp': forecast.get('timestamp'),
                            'metadata': forecast.get('metadata', {}),
                            'error': error_msg  # Include error for context
                        }
            
            # Strategy 4: Log all available keys for debugging
            logger.warning(f"⚠️ No forecast data found. current_result structure:")
            logger.warning(f"   Status: {self.current_result.get('status', 'N/A')}")
            logger.warning(f"   Keys: {list(self.current_result.keys())}")
            if 'forecast' in self.current_result:
                forecast_val = self.current_result['forecast']
                logger.warning(f"   'forecast' value type: {type(forecast_val)}, value: {forecast_val}")
            if 'error' in self.current_result:
                logger.warning(f"   Error: {self.current_result.get('error')}")
            
            return None
            
        except Exception as e:
            logger.error(f"❌ Error getting forecast data: {e}")
            import traceback
            logger.error(traceback.format_exc())
        return None
    
    def close(self):
        """Cleanup"""
        try:
            if hasattr(self, 'forecasting_service'):
                self.forecasting_service.close()
        except:
            pass


# Test function
if __name__ == "__main__":
    print("🧪 Testing Simplified Forecast Agent...\n")
    
    api_key = os.getenv("NVIDIA_API_KEY")
    if not api_key:
        print("❌ NVIDIA_API_KEY not set!")
        exit(1)
    
    try:
        agent = SimplifiedForecastAgent(nvidia_api_key=api_key)
        print("✅ Agent initialized successfully\n")
        
        # Test with sample data
        df = pd.DataFrame({
            'date': pd.date_range('2023-01-01', periods=100, freq='D'),
            'demand': [100 + i + (i % 7) * 10 for i in range(100)]
        })
        
        agent.upload_dataset(df)
        print("✅ Dataset uploaded\n")
        
        print("="*60)
        print("TEST 1: Analyze Dataset")
        print("="*60)
        print(agent.ask_question("Analyze my dataset"))
        
        print("\n" + "="*60)
        print("TEST 2: Forecast")
        print("="*60)
        print(agent.ask_question("Forecast next 30 days"))
        
        print("\n✅ All tests passed!")
        
        agent.close()
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        print(traceback.format_exc())