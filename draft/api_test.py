import os
import openai
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

def test_api_connection():
    """
    测试API连接性
    """
    # 从环境变量获取配置
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    model_name = os.getenv("OPENAI_MODEL_NAME", "gpt-5-chat-latest")
    
    # 检查API密钥
    if not api_key or api_key == "YOUR_API_KEY":
        print("错误: 请在.env文件中设置有效的OPENAI_API_KEY")
        return False
    
    print(f"API密钥: {api_key[:8]}..." if len(api_key) > 8 else "API密钥太短")
    print(f"基础URL: {base_url}")
    print(f"模型名称: {model_name}")
    
    try:
        # 创建OpenAI客户端
        client = openai.OpenAI(
            api_key=api_key,
            base_url=base_url
        )
        
        # 发送测试请求
        print("\n正在测试API连接...")
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "user", "content": "请用一句话回答：API连接测试成功了吗？"}
            ],
            max_tokens=50,
            temperature=0.0
        )
        
        # 输出响应
        answer = response.choices[0].message.content
        print(f"测试成功! 模型回复: {answer}")
        return True
        
    except Exception as e:
        print(f"API连接失败: {str(e)}")
        return False

if __name__ == "__main__":
    print("开始测试API连接性...")
    test_api_connection()