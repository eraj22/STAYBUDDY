import 'package:flutter/material.dart';

/// One labelled group of hostel facts (e.g. "Mess & food").
class HostelInfoGroup {
  const HostelInfoGroup(this.title, this.icon, this.rows);
  final String title;
  final IconData icon;
  final List<MapEntry<String, String>> rows;
}

/// Reads the hostel's saved profile (`mess_info`, `meal_included`,
/// `curfew_hour`) and returns readable, grouped facts. `mess_info` is the one
/// source of truth for mess, safety, attendance and policy answers; the old
/// copy of those answers inside `description` is never shown (it goes stale
/// when the owner edits the profile).
List<HostelInfoGroup> hostelInfoGroups(Map<String, dynamic> hostel) {
  final raw = hostel['mess_info'];
  final p = raw is Map ? Map<String, dynamic>.from(raw) : <String, dynamic>{};

  String text(dynamic v) {
    if (v == null) return '';
    if (v is List) return v.map(text).where((e) => e.isNotEmpty).join(', ');
    final s = v.toString().trim();
    return s == 'null' ? '' : s;
  }

  bool has(String key) => p.containsKey(key) && p[key] != null;
  String yesNo(dynamic v) => v == true || v.toString() == 'true' ? 'Yes' : 'No';

  final mess = <MapEntry<String, String>>[];
  void add(List<MapEntry<String, String>> list, String label, String value) {
    if (value.trim().isNotEmpty) list.add(MapEntry(label, value.trim()));
  }

  // ---- Mess & food ----
  final included = has('mess_included')
      ? p['mess_included'] == true
      : has('available')
          ? p['available'] == true
          : hostel['meal_included'] == true;
  final anyMessData = has('mess_included') || has('available') || has('meals') || has('meal_type') || hostel['meal_included'] != null;
  if (anyMessData) add(mess, 'Mess', included ? 'Included in rent' : 'Not included in rent');
  if (has('extra_mess_charges')) {
    final charges = text(p['mess_charges']);
    add(mess, 'Extra charges', p['extra_mess_charges'] == true ? (charges.isEmpty ? 'Yes' : _money(charges)) : 'None');
  } else if (text(p['mess_charges']).isNotEmpty) {
    add(mess, 'Mess charges', _money(text(p['mess_charges'])));
  }
  if (has('meals_per_day')) add(mess, 'Meals per day', text(p['meals_per_day']));
  if (has('meals')) add(mess, 'Meals', _titleWords(text(p['meals'])));
  if (has('meal_type')) {
    final t = text(p['meal_type']);
    add(mess, 'Food type', t == 'Both' ? 'Veg & non-veg' : t);
  }
  add(mess, 'Meal timings', text(p['meal_timings']).isNotEmpty ? text(p['meal_timings']) : text(p['timing']));
  add(mess, 'Menu', text(p['menu_items']));

  // ---- Safety & security ----
  final safety = <MapEntry<String, String>>[];
  if (has('cctv_installed')) {
    final areas = text(p['cctv_areas']);
    add(safety, 'CCTV', p['cctv_installed'] == true ? (areas.isEmpty ? 'Yes' : 'Yes — $areas') : 'No');
  }
  if (has('entry_card_system')) add(safety, 'Entry card', yesNo(p['entry_card_system']));
  if (has('warden_onsite')) add(safety, 'Warden on site', yesNo(p['warden_onsite']));
  add(safety, 'Guard shifts', text(p['guard_shifts']));

  // ---- Attendance & curfew ----
  final attendance = <MapEntry<String, String>>[];
  if (has('attendance_system')) {
    final methods = text(p['attendance_methods']).isNotEmpty ? text(p['attendance_methods']) : text(p['attendance_type']);
    add(attendance, 'Attendance', p['attendance_system'] == true ? (methods.isEmpty || methods == 'None' ? 'Yes' : 'Yes — $methods') : 'No');
  }
  if (has('has_curfew')) {
    final time = text(p['curfew_time']);
    add(attendance, 'Curfew', p['has_curfew'] == true ? (time.isEmpty ? 'Yes' : time) : 'No curfew');
  } else if (hostel['curfew_hour'] != null) {
    final h = int.tryParse('${hostel['curfew_hour']}');
    if (h != null) add(attendance, 'Curfew', '${h % 12 == 0 ? 12 : h % 12}:00 ${h < 12 ? 'AM' : 'PM'}');
  }
  if (has('late_entry_allowed')) add(attendance, 'Late entry', p['late_entry_allowed'] == true ? 'Allowed' : 'Not allowed');
  if (has('parent_absence_notification')) add(attendance, 'Guardians told of absence', yesNo(p['parent_absence_notification']));

  // ---- Policies & payments ----
  final policies = <MapEntry<String, String>>[];
  add(policies, 'Guests', text(p['guest_policy']));
  add(policies, 'Payment methods', text(p['payment_methods']));
  if (has('fine_policy')) {
    final details = text(p['fine_details']);
    add(policies, 'Fines', p['fine_policy'] == true ? (details.isEmpty ? 'Yes' : details) : 'No fines');
  }

  return [
    if (mess.isNotEmpty) HostelInfoGroup('Mess & food', Icons.restaurant_rounded, mess),
    if (safety.isNotEmpty) HostelInfoGroup('Safety & security', Icons.shield_outlined, safety),
    if (attendance.isNotEmpty) HostelInfoGroup('Attendance & curfew', Icons.schedule_rounded, attendance),
    if (policies.isNotEmpty) HostelInfoGroup('Guests, fees & fines', Icons.policy_outlined, policies),
  ];
}

/// The hostel's own description without the registration answers that used
/// to be copied into it ("Mess Included: Yes", ...).
String hostelAboutText(dynamic description) {
  final value = (description ?? '').toString();
  if (value.trim() == 'null') return '';
  final metadata = RegExp(r'^(Mess Included|Extra Mess Charges|Mess Charges|Meals Per Day|Meal Type|Meal Timings|Menu Items|Attendance System|Entry Card System|CCTV Installed|CCTV Areas|Warden Onsite|Guard Shifts|Curfew|Curfew Time|Attendance Type|Late Entry Allowed|Guardian Absence Notification|Guest Policy|Payment Methods|Fine Policy|Fine Details|Additional Rules|Additional Facilities|Additional Rules Notes):');
  return value
      .split('\n')
      .where((line) => !metadata.hasMatch(line.trim()))
      .map((line) => line.startsWith('Profile Summary: ') ? line.substring(17) : line)
      .join('\n')
      .trim();
}

String _money(String v) => RegExp(r'^\d+(\.\d+)?$').hasMatch(v) ? 'Rs $v' : v;

String _titleWords(String v) => v.split(', ').map((w) => w.isEmpty ? w : w[0].toUpperCase() + w.substring(1)).join(', ');
