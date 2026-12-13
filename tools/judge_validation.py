"""Second, separately reported panel written after the scoring rules in fa78cd79."""
VALIDATION = {
    "ko": (
        ("reuse", "10", "캐시는 CPU 옆에 있고, 같은 값을 여러 번 읽을 때 쓰려고 그 값을 보관한다."),
        ("effect", "01", "주기억장치까지 갈 때 80ns가 필요하지만 캐시에서 찾으면 4ns면 충분하다."),
        ("both", "11", "캐시는 반복해서 읽는 값을 연산 장치 곁에 보관한다. 여기에 있으면 RAM보다 대기 시간이 짧다."),
        ("topic", "00", "이 컴퓨터는 캐시 용량이 8MB이고 주기억장치 용량은 16GB다."),
    ),
    "en": (
        ("comparison", "01", "Red light is scattered less efficiently than blue light."),
        ("topic", "00", "At sunset the sky can appear orange. The Sun is a star."),
        ("agent", "10", "When sunlight travels through air, nitrogen molecules scatter it."),
        ("both", "11", "The molecules that make up air scatter the Sun's light. Red is scattered less than blue."),
    ),
    "ja": (
        ("both", "11", "水蒸気は冷やされて液体の小さな滴に変わる。滴は互いに合わさって大きくなり、重力で落ちる。"),
        ("growth", "01", "小さな水滴が集まって大きな滴になり、重力に引かれて落下する。"),
        ("reverse", "00", "太陽に温められた海の水は蒸発して水蒸気になる。"),
        ("cooling", "10", "空気中の水蒸気が冷やされると液体の水滴に変わる。この説明はここまでとする。"),
    ),
    "es": (
        ("topic", "00", "La fotosíntesis tiene lugar en los cloroplastos de las plantas."),
        ("both", "11", "En la fotosíntesis, la energía luminosa permite convertir el agua y el CO₂ en azúcar."),
        ("energy", "10", "Para la fotosíntesis se necesita la energía que aporta la luz solar."),
        ("reaction", "01", "La glucosa se fabrica en la fotosíntesis a partir de dióxido de carbono y agua."),
    ),
}
