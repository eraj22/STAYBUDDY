class AiRecommendation {
  final String hostelId;
  final String hostelName;
  final String hostelType;
  final String area;
  final double latitude;
  final double longitude;
  final double singleRoomPrice;
  final double distanceFromFastKm;
  final double overallRating;
  final double hybridScore;
  final double cbScore;
  final double cfScore;
  final String studentType;
  final double alphaUsed;

  AiRecommendation({
    required this.hostelId,
    required this.hostelName,
    required this.hostelType,
    required this.area,
    required this.latitude,
    required this.longitude,
    required this.singleRoomPrice,
    required this.distanceFromFastKm,
    required this.overallRating,
    required this.hybridScore,
    required this.cbScore,
    required this.cfScore,
    required this.studentType,
    required this.alphaUsed,
  });

  factory AiRecommendation.fromJson(Map<String, dynamic> json) {
    return AiRecommendation(
      hostelId: json['hostel_id'].toString(),
      hostelName: json['hostel_name'].toString(),
      hostelType: json['hostel_type'].toString(),
      area: json['area'].toString(),
      latitude: (json['latitude'] as num).toDouble(),
      longitude: (json['longitude'] as num).toDouble(),
      singleRoomPrice: (json['single_room_price'] as num).toDouble(),
      distanceFromFastKm: (json['distance_from_fast_km'] as num).toDouble(),
      overallRating: (json['overall_rating'] as num).toDouble(),
      hybridScore: (json['hybrid_score'] as num).toDouble(),
      cbScore: (json['cb_score'] as num).toDouble(),
      cfScore: (json['cf_score'] as num).toDouble(),
      studentType: json['student_type'].toString(),
      alphaUsed: (json['alpha_used'] as num).toDouble(),
    );
  }
}