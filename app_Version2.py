import argparse
import math
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline


DEFAULT_MODEL_PATH = Path("models/bag_price_model.joblib")


def choose_from_menu(label: str, choices: list[str]) -> str | None:
    print(f"\n{label}을(를) 선택하세요.")
    for number, choice in enumerate(choices, start=1):
        print(f"  {number}. {choice}")
    print("  0. 종료")

    while True:
        answer = input("번호 입력: ").strip()

        if answer == "0":
            return None

        try:
            index = int(answer)
        except ValueError:
            index = 0

        if 1 <= index <= len(choices):
            return choices[index - 1]

        print(f"1부터 {len(choices)} 사이의 번호를 입력해주세요.")


def choose_bag(
    options: list[dict[str, str]],
    model: Pipeline | TransformedTargetRegressor,
    features: list[str],
    bag_number: int,
) -> tuple[str, str, str, float] | None:
    brands = sorted({item["brand"] for item in options})
    brand = choose_from_menu(f"{bag_number}번째 가방 브랜드", brands)
    if brand is None:
        return None

    brand_options = [item for item in options if item["brand"] == brand]
    subcategories = sorted({item["subcategory"] for item in brand_options})
    subcategory = choose_from_menu(f"{bag_number}번째 가방 종류", subcategories)
    if subcategory is None:
        return None

    matching_options = [
        item for item in brand_options
        if item["subcategory"] == subcategory
    ]
    titles = sorted({item["title"] for item in matching_options})
    title = choose_from_menu(f"{bag_number}번째 상품명", titles)
    if title is None:
        return None

    input_data = pd.DataFrame(
        [{"brand": brand, "subcategory": subcategory, "title": title}],
        columns=features,
    )
    estimated_price = float(model.predict(input_data)[0])
    return brand, subcategory, title, estimated_price


def enter_seller_price() -> float:
    while True:
        answer = input("판매자 등록가 (USD): ").strip()
        try:
            price = float(answer.replace(",", "").removeprefix("$"))
        except ValueError:
            price = math.nan

        if math.isfinite(price) and price > 0:
            return price

        print("0보다 큰 유효한 금액을 입력해주세요. (예: 1250.00)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="중고 명품 가방 예상 매물가 조회 및 비교"
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="학습된 joblib 파일 경로",
    )
    args = parser.parse_args()

    if not args.model.exists():
        raise SystemExit(
            f"모델 파일을 찾을 수 없습니다: {args.model}\n"
            "먼저 python train.py를 실행해주세요."
        )

    artifact = joblib.load(args.model)
    model = artifact["model"]
    features = artifact["features"]
    options = artifact["options"]

    feature = choose_from_menu(
        "기능",
        [
            "가방 예상 매물가 조회",
            "두 가방 예상 매물가 비교",
            "판매자 등록가와 예상 매물가 비교",
        ],
    )
    if feature is None:
        return

    first_bag = choose_bag(options, model, features, 1)
    if first_bag is None:
        return

    first_brand, first_subcategory, first_title, first_price = first_bag
    if feature == "가방 예상 매물가 조회":
        print(
            f"\n예상 매물가 ({first_brand} / {first_subcategory} / "
            f"{first_title}): ${first_price:,.2f} USD"
        )
        return

    if feature == "판매자 등록가와 예상 매물가 비교":
        seller_price = enter_seller_price()
        print(f"\n상품: {first_brand} / {first_subcategory} / {first_title}")
        print(f"예상 매물가: ${first_price:,.2f} USD")
        print(f"판매자 등록가: ${seller_price:,.2f} USD")

        expected_cents = round(first_price, 2)
        seller_cents = round(seller_price, 2)
        difference = abs(seller_cents - expected_cents)
        percentage = difference / expected_cents * 100
        if seller_cents > expected_cents:
            print(
                f"판매자 가격이 예상가보다 ${difference:,.2f} USD "
                f"({percentage:.2f}%) 높습니다."
            )
        elif seller_cents < expected_cents:
            print(
                f"판매자 가격이 예상가보다 ${difference:,.2f} USD "
                f"({percentage:.2f}%) 낮습니다."
            )
        else:
            print("판매자 가격과 예상 매물가가 같습니다.")
        return

    second_bag = choose_bag(options, model, features, 2)
    if second_bag is None:
        return

    second_brand, second_subcategory, second_title, second_price = second_bag
    print("\n가방별 예상 매물가:")
    print(
        f"  1. {first_brand} / {first_subcategory} / {first_title}: "
        f"${first_price:,.2f} USD"
    )
    print(
        f"  2. {second_brand} / {second_subcategory} / {second_title}: "
        f"${second_price:,.2f} USD"
    )

    difference = abs(first_price - second_price)
    if first_price > second_price:
        print(f"\n첫 번째 가방이 ${difference:,.2f} USD 더 비쌉니다.")
    elif second_price > first_price:
        print(f"\n두 번째 가방이 ${difference:,.2f} USD 더 비쌉니다.")
    else:
        print("\n두 가방의 예상 매물가는 같습니다.")


if __name__ == "__main__":
    main()