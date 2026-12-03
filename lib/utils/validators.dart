import 'package:flutter/services.dart';

/// One set of input rules for the whole app. The backend applies the same
/// rules (see isPassword / isPkPhone / isCnic in STAYBUDDY-main), so a form
/// can never accept something the server will refuse.
class Validators {
  Validators._();

  static final RegExp _email = RegExp(r'^[^\s@]+@[^\s@]+\.[^\s@]+$');
  static final RegExp _name = RegExp(r"^[A-Za-z؀-ۿ .'-]+$");
  static final RegExp _place = RegExp(r"^[A-Za-z0-9؀-ۿ .,'#/()-]+$");

  /// 8+ characters with at least one letter and one number.
  static String? password(String? value) {
    final text = value ?? '';
    if (text.isEmpty) return 'Enter a password';
    if (text.length < 8) return 'Password must be at least 8 characters';
    if (!RegExp(r'[A-Za-z]').hasMatch(text) || !RegExp(r'\d').hasMatch(text)) {
      return 'Password must include a letter and a number';
    }
    return null;
  }

  static const String passwordHint = 'At least 8 characters, with a letter and a number';

  /// Pakistani mobile number: exactly 11 digits starting with 03.
  static String? phone(String? value, {bool required = true}) {
    final text = (value ?? '').trim();
    if (text.isEmpty) return required ? 'Enter a phone number' : null;
    if (!RegExp(r'^\d{11}$').hasMatch(text)) return 'Phone number must be exactly 11 digits';
    if (!text.startsWith('03')) return 'Phone number must start with 03';
    return null;
  }

  /// CNIC / B-Form: exactly 13 digits (dashes are not typed).
  static String? cnic(String? value, {bool required = true}) {
    final text = (value ?? '').replaceAll('-', '').trim();
    if (text.isEmpty) return required ? 'Enter a CNIC number' : null;
    if (!RegExp(r'^\d{13}$').hasMatch(text)) return 'CNIC must be exactly 13 digits';
    return null;
  }

  static String? email(String? value, {bool required = true}) {
    final text = (value ?? '').trim();
    if (text.isEmpty) return required ? 'Enter an email address' : null;
    if (!_email.hasMatch(text)) return 'Enter a valid email address';
    return null;
  }

  /// A person's name: letters, spaces, dots, apostrophes and dashes only.
  static String? personName(String? value, {bool required = true, String label = 'Name'}) {
    final text = (value ?? '').trim();
    if (text.isEmpty) return required ? 'Enter a $label' : null;
    if (text.length < 2) return '$label is too short';
    if (!_name.hasMatch(text)) return '$label can contain letters and spaces only';
    return null;
  }

  /// A place, city or address: must contain letters, never a negative number.
  static String? place(String? value, {bool required = true, String label = 'Place'}) {
    final text = (value ?? '').trim();
    if (text.isEmpty) return required ? 'Enter a $label' : null;
    if (text.startsWith('-')) return '$label cannot be negative';
    if (!RegExp(r'[A-Za-z؀-ۿ]').hasMatch(text)) return '$label must contain letters';
    if (!_place.hasMatch(text)) return '$label has characters that are not allowed';
    return null;
  }

  /// Whole numbers that can't be negative (rooms, beds, capacity, rent).
  static String? nonNegativeInt(String? value, {bool required = true, String label = 'Value', int? min, int? max}) {
    final text = (value ?? '').trim();
    if (text.isEmpty) return required ? 'Enter $label' : null;
    final number = int.tryParse(text);
    if (number == null) return '$label must be a whole number';
    if (number < 0) return '$label cannot be negative';
    if (min != null && number < min) return '$label must be at least $min';
    if (max != null && number > max) return '$label must be at most $max';
    return null;
  }

  /// Input formatters so wrong characters can't be typed at all.
  static List<TextInputFormatter> get phoneFormatters => [
        FilteringTextInputFormatter.digitsOnly,
        LengthLimitingTextInputFormatter(11),
      ];

  static List<TextInputFormatter> get cnicFormatters => [
        FilteringTextInputFormatter.digitsOnly,
        LengthLimitingTextInputFormatter(13),
      ];

  static List<TextInputFormatter> get digitsOnly => [FilteringTextInputFormatter.digitsOnly];

  static List<TextInputFormatter> get decimalOnly => [
        FilteringTextInputFormatter.allow(RegExp(r'^\d*\.?\d{0,2}')),
      ];

  static List<TextInputFormatter> get nameFormatters => [
        FilteringTextInputFormatter.allow(RegExp(r"[A-Za-z؀-ۿ .'-]")),
        LengthLimitingTextInputFormatter(80),
      ];

  static List<TextInputFormatter> get placeFormatters => [
        FilteringTextInputFormatter.deny(RegExp(r'^-')),
        LengthLimitingTextInputFormatter(160),
      ];
}
