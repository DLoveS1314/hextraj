"""测试 H3 Tokenizer"""
import sys
sys.path.insert(0, r"E:\FILE\论文\code\mixtraj-h3-maritime-forecasting\src")

print("=" * 60)
print("测试 H3 Tokenizer")
print("=" * 60)

try:
    from mixtraj.h3_tokenizer import H3Tokenizer
    
    print("\n[1] 初始化 H3Tokenizer...")
    tokenizer = H3Tokenizer(resolution=10)
    print(f"    ✅ H3Tokenizer 初始化成功")
    print(f"    词表大小：{tokenizer.get_vocab_size()}")
    
    print("\n[2] 测试经纬度转换...")
    test_cases = [
        (51.0, -2.0),   # 英吉利海峡
        (50.5, 0.0),    # 英吉利海峡中部
        (48.5, -5.0),   # 法国西海岸
    ]
    
    for lat, lon in test_cases:
        h3_cell = tokenizer.latlng_to_h3(lat, lon)
        token = tokenizer.latlng_to_token(lat, lon)
        print(f"    ({lat}, {lon}) -> H3: {h3_cell} -> Token: {token}")
    
    print("\n[3] 测试轨迹转换...")
    trajectory = [
        (51.0, -2.0),
        (51.1, -2.1),
        (51.2, -2.2),
        (51.3, -2.3),
        (51.4, -2.4),
    ]
    tokens = tokenizer.trajectory_to_tokens(trajectory)
    token_ids = tokenizer.tokens_to_ids(tokens)
    print(f"    轨迹长度：{len(trajectory)}")
    print(f"    Token 数量：{len(tokens)}")
    print(f"    Token IDs：{token_ids}")
    
    print("\n[4] 测试逆转换...")
    recovered_tokens = tokenizer.ids_to_tokens(token_ids)
    print(f"    恢复的 Tokens：{recovered_tokens}")
    
    print("\n" + "=" * 60)
    print("✅ H3 Tokenizer 测试通过！")
    print("=" * 60)
    
except Exception as e:
    print(f"\n❌ 测试失败：{e}")
    import traceback
    traceback.print_exc()
