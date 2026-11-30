String formatPkr(dynamic value) {
  final amount = value is num ? value : num.tryParse('${value ?? ''}') ?? 0;
  final decimals = amount % 1 == 0 ? 0 : 2;
  final fixed = amount.toStringAsFixed(decimals);
  final parts = fixed.split('.');
  final grouped = parts.first.replaceAllMapped(
    RegExp(r'\B(?=(\d{3})+(?!\d))'),
    (match) => ',',
  );
  return 'PKR $grouped${parts.length > 1 ? '.${parts[1]}' : ''}';
}
